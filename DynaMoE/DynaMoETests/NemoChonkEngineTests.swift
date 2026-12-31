//
//  NemoChonkEngineTests.swift
//  DynaMoE
//
//  Phase 3: the engine branch that makes a Mistral 5 Nano turn reachable.
//
//  Two halves. The budget arithmetic is pure and runs with no model. The
//  launch path is exercised through `CompletionEngine.launchTurn` with the
//  shared engine configured the way the app configures it: the branch is
//  reachable, it is ordered before the generic decode loop, and its refusals
//  name the family instead of dying on "Embedding weight tensor not found".
//  The cases that read the published snapshot skip when it is absent or
//  incomplete; the real-turn case is opt-in (/tmp/dynamoe_nemochonk_turn).
//

import XCTest
import HTTPTypes
@testable import DynaMoE

final class NemoChonkEngineTests: XCTestCase {

    /// The engine configuration and operator defaults this case found, put
    /// back by `unconfigure()`.
    private var savedEngineConfiguration: CompletionEngine.ConfigurationSnapshot?
    private var savedOperatorDefaults: (() -> Void)?

    // MARK: - Fixtures

    private func publishedSnapshot() throws -> URL {
        let hub = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(
                ".cache/huggingface/hub/models--mistralai--NemoChonk-Nano-95B-A7B-Preview/snapshots"
            )
        guard let entries = try? FileManager.default.contentsOfDirectory(
            at: hub, includingPropertiesForKeys: nil
        ) else {
            throw XCTSkip("the NemoChonk hub directory is missing")
        }
        guard let snapshot = entries.sorted(by: { $0.lastPathComponent < $1.lastPathComponent })
            .first(where: {
                nemoChonkSnapshotIsComplete($0)
            }) else {
            throw XCTSkip("the NemoChonk snapshot is not downloaded")
        }
        return snapshot
    }

    private func publishedConfig() throws -> NemoChonkConfig {
        try NemoChonkConfig.decode(
            contentsOf: try publishedSnapshot().appendingPathComponent("params.json")
        )
    }

    /// The bridged `ModelConfig` the app sees for this family: no `config.json`
    /// exists, so `ModelConfig.nemoChonkBridge` synthesizes one from
    /// `params.json` (publishing the 262,144 policy ceiling as
    /// `max_position_embeddings` and keeping 1,048,576 in
    /// `checkpointDeclaredMaxPositionEmbeddings`).
    private func bridgedConfig() throws -> ModelConfig {
        let snapshot = try publishedSnapshot()
        return try XCTUnwrap(ModelConfig.nemoChonkBridge(snapshot))
    }

    private func request(
        promptTokenIds: [UInt32] = [1, 36, 3745, 3, 21424, 4],
        images: [TurnImage] = [],
        maxTokens: Int = 4
    ) -> CompletionTurnRequest {
        CompletionTurnRequest(
            promptTokenIds: promptTokenIds,
            formattedPrompt: "<s>[INST]Hello[/INST]",
            sessionId: nil,
            sampling: TurnSampling(
                temperature: 0, topP: 1, minP: 0, topK: 1,
                repetitionPenalty: 1, maxTokens: maxTokens
            ),
            memory: TurnMemorySettings(
                executionMode: .residentRAM, budgetMode: .unrestricted, kvPrecision: .fp32
            ),
            agentToolsEnabled: false,
            thinkingEnabled: false,
            images: images
        )
    }

    private func message(_ error: Error) -> String {
        (error as? CompletionLaunchError)?.errorDescription ?? "\(error)"
    }

    // MARK: - Budget arithmetic

    func testTheHostForwardPricesItsOwnPerPositionBytes() throws {
        let config = try publishedConfig()
        // 8 sparse blocks x 2 (K and V) x 1 KV head x 256 x 4 bytes = 16,384,
        // plus the indexer's own K row: 8 x 128 x 4 = 4,096. The BF16 figure
        // `kvBytesPerPosition` is half the KV term and omits the indexer, so
        // pricing from it would provision twice the rows the host allocates.
        XCTAssertEqual(NemoChonkContextBudget.hostBytesPerPosition(config), 20_480)
        XCTAssertEqual(config.kvBytesPerPosition, 8_192)
        XCTAssertGreaterThan(
            NemoChonkContextBudget.hostBytesPerPosition(config),
            config.kvBytesPerPosition
        )
    }

    func testTheFixedStateIsTheGDPRecurrentAndConvState() throws {
        let config = try publishedConfig()
        let expected = config.gdpBlockIndices.count
            * (config.gdpStateBytesPerBlock + config.gdpConvStateBytesPerBlock)
        XCTAssertEqual(NemoChonkContextBudget.fixedStateBytes(config), expected)
        XCTAssertEqual(config.gdpBlockIndices.count, 32)
        XCTAssertEqual(NemoChonkContextBudget.fixedStateBytes(config), 31_653_888)
    }

    /// The engine's affordable context is the PLAN's answer, not a second
    /// hand-rolled division.
    ///
    /// There used to be two implementations: the plan's (a binary search over
    /// `fixedBytes`, which charges the converted MXFP8 buffers) and a division
    /// in `NemoChonkContextBudget` that subtracted only `fixedStateBytes`. The
    /// engine called the second one, so on a tight budget it over-provisioned
    /// by ~120k positions (2.3 GiB / 20,480 B) and the plan's own number was
    /// production-dead code.
    func testTheAffordableContextIsThePlansAnswer() throws {
        let config = try publishedConfig()
        let snapshot = try publishedSnapshot()
        let engine = try DynaMoeEngine(filePath: snapshot.path)
        let summary = try engine.getSummary()
        let catalog = NemoChonkWeightCatalog(metadata: summary.tensors)
        defer { withExtendedLifetime(engine) {} }
        let ceiling = 32_768
        let plan = NemoChonkMemoryPlan.make(
            config: config, catalog: catalog, contextLength: ceiling
        )

        XCTAssertEqual(
            NemoChonkContextBudget.affordableContextLength(
                config: config, catalog: catalog, budgetGB: 1_000_000, ceiling: ceiling
            ),
            ceiling
        )
        XCTAssertEqual(
            NemoChonkContextBudget.affordableContextLength(
                config: config, catalog: catalog, budgetGB: 0, ceiling: ceiling
            ),
            1
        )
        XCTAssertEqual(
            NemoChonkContextBudget.affordableContextLength(
                config: config, catalog: catalog, budgetGB: .nan, ceiling: ceiling
            ),
            1
        )
        // A budget that lands strictly inside the range: the answer is the
        // plan's, which charges the converted MXFP8 buffers as well as the
        // fixed state.
        let budgetGB = 2.6
        let expected = plan.affordableContextLength(budgetGB: budgetGB)
        XCTAssertGreaterThan(expected, 1)
        XCTAssertLessThan(expected, ceiling)
        XCTAssertEqual(
            NemoChonkContextBudget.affordableContextLength(
                config: config, catalog: catalog, budgetGB: budgetGB, ceiling: ceiling
            ),
            expected
        )
        // And the old division's answer is NOT this one: it ignored the
        // converted buffers (2.30 GiB), so it would have provisioned more.
        let old = Int(
            (budgetGB * 1_073_741_824 - Double(NemoChonkContextBudget.fixedStateBytes(config)))
                / Double(NemoChonkContextBudget.hostBytesPerPosition(config))
        )
        XCTAssertGreaterThan(old, expected, "the two implementations must not agree")
    }

    /// The provisioned context the engine reports for the published checkpoint
    /// is what the prompt is refused against, and it is no longer a hard-coded
    /// 32,768: the 32,768 constant is the FLOOR, the policy ceiling is 262,144,
    /// and the machine's KV budget answers inside that.
    ///
    /// This is the issue #152 scenario: a 43,933-position prompt on a 128 GB
    /// machine whose budget affords far more than 32,768 positions.
    func testTheProvisionedContextIsNoLongerCappedAt32768() throws {
        let snapshot = try publishedSnapshot()
        let config = try bridgedConfig()
        let engine = try DynaMoeEngine(filePath: snapshot.path)
        let summary = try engine.getSummary()
        defer { withExtendedLifetime(engine) {} }
        let memory = TurnMemorySettings(
            executionMode: .residentRAM, budgetMode: .unrestricted, kvPrecision: .fp32
        )
        let provisioned = try XCTUnwrap(CompletionEngine.provisionedContextLength(
            config: config, summary: summary, modelPath: snapshot.path, memory: memory
        ))
        // `provisionedRows` caps the floor by `affordable`, and on a 16 GB Mac
        // `budgetGB` bottoms out at 0.25 GB (less than the ~2.33 GiB of fixed
        // state + converted weights), where `affordableContextLength` returns 1.
        // Gate the `>= 32,768` assertion on a machine whose budget affords the
        // floor (>= 24 GB physical RAM, like the `>= 64` guard below).
        let physicalGB = Double(ProcessInfo.processInfo.physicalMemory) / 1_073_741_824
        if physicalGB >= 24 {
            XCTAssertGreaterThanOrEqual(provisioned, NemoChonkContextBudget.minimumProvisionedRows)
        } else {
            XCTAssertGreaterThanOrEqual(provisioned, 1)
        }
        XCTAssertLessThanOrEqual(
            provisioned, KVCacheProvisioning.absoluteMaxProvisionedRows
        )
        // The 32,768 floor is a FLOOR: a machine whose budget affords more
        // provisions more, and the 43,933-position prompt of #152 is inside it.
        if physicalGB >= 64 {
            XCTAssertGreaterThan(
                provisioned, 43_933,
                "a \(Int(physicalGB)) GB machine must provision past the old 32,768 cap"
            )
            XCTAssertFalse(LocalContextPolicy.shouldCompact(
                promptTokens: 26_982, window: provisioned, reservedTokens: 8_192
            ), "the 26,982-token prompt the odometer showed must not be pre-compacted")
        }
    }

    /// `provisionedContextLength` prices NemoChonk with the SAME host matrix
    /// cache and vision-decoded weight charges `launchTurn` uses: a host turn
    /// (`dynamoe_nemochonk_device_off` or no Metal) charges up to 24 GiB of host
    /// matrix cache, and a turn carrying images charges `visionDecodedBytes`.
    /// Omitting them overstated the window on constrained machines.
    func testProvisionedContextLengthPricesHostCacheAndVisionCharges() throws {
        let snapshot = try publishedSnapshot()
        let config = try bridgedConfig()
        let nemoConfig = try publishedConfig()
        let engine = try DynaMoeEngine(filePath: snapshot.path)
        let summary = try engine.getSummary()
        defer { withExtendedLifetime(engine) {} }
        let catalog = NemoChonkWeightCatalog(metadata: summary.tensors)
        // Pick `budgetGB` directly (and pass the matching `physicalGB` with
        // `.unrestricted` so `KVCacheProvisioning.budgetGB` reproduces it):
        // `budgetGB = fixedBytes(device, positions: 100_000) + 0.5 GB`, which
        // sits strictly between the device text plan's fixed cost and the
        // 262,144 ceiling, so the extra host-cache / vision terms provably
        // lower `affordableContextLength` without flooring at 1.
        let policyCeiling = NemoChonkContextBudget.policyCeilingRows(for: config)
        let ceilingContext = min(policyCeiling, nemoConfig.maxPositionEmbeddings)
        let probePlan = NemoChonkMemoryPlan.make(
            config: nemoConfig, catalog: catalog, contextLength: ceilingContext,
            hostMatrixCacheBytes: 0, includesVisionDecodedWeights: false
        )
        // `affordableContextLength` compares `fixedBytes - denseWeightBytes`
        // against `budgetGB` (which already had dense weights subtracted).
        let nonDenseFixed = probePlan.fixedBytes(positions: 100_000) - probePlan.denseWeightBytes
        let targetBudgetGB = Double(nonDenseFixed) / 1_073_741_824 + 0.5
        let denseGB = Double(probePlan.denseWeightBytes) / 1_073_741_824
        // `budgetGB = max(0.25, physicalGB * 0.75 - denseGB - 2.5)` for `.unrestricted`.
        let physicalGB = (targetBudgetGB + denseGB + 2.5) / 0.75
        let budgetGB = KVCacheProvisioning.budgetGB(
            physicalGB: physicalGB, modelFootprintGB: denseGB,
            budgetMode: .unrestricted, residentFootprintGB: denseGB
        )
        let unrestrictedMemory = TurnMemorySettings(
            executionMode: .residentRAM, budgetMode: .unrestricted, kvPrecision: .fp16
        )

        let deviceWindow = try XCTUnwrap(CompletionEngine.provisionedContextLength(
            config: config, summary: summary, modelPath: snapshot.path, memory: unrestrictedMemory,
            includesVision: false, nemoDeviceDisabled: false, physicalGB: physicalGB
        ))
        let hostWindow = try XCTUnwrap(CompletionEngine.provisionedContextLength(
            config: config, summary: summary, modelPath: snapshot.path, memory: unrestrictedMemory,
            includesVision: false, nemoDeviceDisabled: true, physicalGB: physicalGB
        ))
        let visionWindow = try XCTUnwrap(CompletionEngine.provisionedContextLength(
            config: config, summary: summary, modelPath: snapshot.path, memory: unrestrictedMemory,
            includesVision: true, nemoDeviceDisabled: false, physicalGB: physicalGB
        ))

        let expectedDevice = NemoChonkMemoryPlan.make(
            config: nemoConfig, catalog: catalog, contextLength: ceilingContext,
            hostMatrixCacheBytes: 0, includesVisionDecodedWeights: false
        ).affordableContextLength(budgetGB: budgetGB)
        let expectedHost = NemoChonkMemoryPlan.make(
            config: nemoConfig, catalog: catalog, contextLength: ceilingContext,
            hostMatrixCacheBytes: NemoChonkSnapshotWeights.defaultMatrixCacheTotalByteLimit,
            includesVisionDecodedWeights: false
        ).affordableContextLength(budgetGB: budgetGB)
        let expectedVision = NemoChonkMemoryPlan.make(
            config: nemoConfig, catalog: catalog, contextLength: ceilingContext,
            hostMatrixCacheBytes: 0, includesVisionDecodedWeights: true
        ).affordableContextLength(budgetGB: budgetGB)

        XCTAssertEqual(deviceWindow, expectedDevice)
        XCTAssertEqual(hostWindow, expectedHost)
        XCTAssertEqual(visionWindow, expectedVision)
        XCTAssertGreaterThan(deviceWindow, 1, "precondition: budget is above the 1-row floor")
        XCTAssertLessThan(deviceWindow, ceilingContext, "precondition: budget binds below the policy ceiling")
        XCTAssertLessThan(hostWindow, deviceWindow, "host matrix cache must reduce the affordable window")
        XCTAssertLessThan(visionWindow, deviceWindow, "decoded vision weights must reduce the affordable window")
    }

    func testRoutedExpertsAreNotChargedAsDense() {
        XCTAssertTrue(NemoChonkContextBudget.isRoutedExpert("layers.5.experts.0.w1.weight"))
        XCTAssertFalse(NemoChonkContextBudget.isRoutedExpert("layers.5.shared_experts.w1.weight"))
        XCTAssertFalse(NemoChonkContextBudget.isRoutedExpert("layers.5.attention.wq.weight"))
    }

    /// The bridge publishes the family's POLICY ceiling as the bridged config's
    /// `max_position_embeddings`: the checkpoint's declared window through
    /// `KVCacheProvisioning.policyMaxRows`'s 262,144 absolute maximum, never
    /// below the 32,768 floor. The KV plan decides what the machine affords
    /// inside it.
    ///
    /// A flat 32,768 used to be the ceiling, which refused a 43,933-position
    /// prompt on a 128 GB machine whose budget held far more than that; the
    /// constant is now a FLOOR only.
    func testTheBridgePublishesTheProvisionedCeiling() throws {
        let snapshot = try publishedSnapshot()
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("NemoChonkBridge-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: directory) }
        try Data(contentsOf: snapshot.appendingPathComponent("params.json"))
            .write(to: directory.appendingPathComponent("params.json"))
        let bridged = try XCTUnwrap(ModelConfig.nemoChonkBridge(directory))
        // The checkpoint declares 1,048,576 positions; the policy maximum is
        // 262,144 and that is what the bridged config advertises.
        XCTAssertEqual(
            bridged.maxPositionEmbeddings,
            KVCacheProvisioning.absoluteMaxProvisionedRows
        )
        XCTAssertEqual(bridged.maxPositionEmbeddings, 262_144)
        // The policy ceiling is published as `max_position_embeddings`, while
        // the checkpoint's REAL 1,048,576 declaration stays available for
        // Settings' `localCeilingBasis` (so Settings says `.policyMaximum(declared:
        // 1_048_576)` rather than "checkpoint's own 262,144-position limit").
        XCTAssertEqual(
            bridged.declaredMaxPositionEmbeddings,
            KVCacheProvisioning.absoluteMaxProvisionedRows
        )
        XCTAssertEqual(bridged.checkpointDeclaredMaxPositionEmbeddings, 1_048_576)
        XCTAssertEqual(
            KVCacheProvisioning.localCeilingBasis(config: bridged),
            .policyMaximum(declared: 1_048_576)
        )
        XCTAssertEqual(
            KVCacheProvisioning.policyMaxRows(config: bridged),
            KVCacheProvisioning.absoluteMaxProvisionedRows
        )
        XCTAssertEqual(
            NemoChonkContextBudget.policyCeilingRows(for: bridged),
            KVCacheProvisioning.absoluteMaxProvisionedRows
        )
        // A config that did NOT come through the bridge and declares the
        // checkpoint's 1M window gets the same policy ceiling.
        var declared = ModelConfig()
        declared.maxPositionEmbeddings = 1_048_576
        XCTAssertEqual(KVCacheProvisioning.policyMaxRows(config: declared), 262_144)
        XCTAssertEqual(
            NemoChonkContextBudget.policyCeilingRows(for: declared),
            KVCacheProvisioning.absoluteMaxProvisionedRows
        )
        // The 32,768 floor still applies to a checkpoint declaring less, and to
        // a config that declares nothing.
        XCTAssertEqual(
            NemoChonkContextBudget.policyCeilingRows(for: nil),
            NemoChonkContextBudget.minimumProvisionedRows
        )
        XCTAssertEqual(NemoChonkContextBudget.minimumProvisionedRows, 32_768)

        var small = ModelConfig()
        small.maxPositionEmbeddings = 8_192
        XCTAssertEqual(
            NemoChonkContextBudget.policyCeilingRows(for: small),
            NemoChonkContextBudget.minimumProvisionedRows
        )
    }

    // MARK: - Shard containment

    /// A shard whose symlink resolves to a SIBLING directory that merely shares
    /// the snapshot's path prefix is outside the snapshot. The old containment
    /// test was a bare string prefix (`hasPrefix(snapshotResolved)`) plus
    /// `contains("/blobs")`, so both of those passed.
    func testAShardResolvingToASiblingPrefixDirectoryIsRefused() throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("NemoChonkPreflight-\(UUID().uuidString)", isDirectory: true)
        let hub = root.appendingPathComponent("hub", isDirectory: true)
        let snapshot = hub.appendingPathComponent("snapshots/rev", isDirectory: true)
        let sibling = hub.appendingPathComponent("snapshots/rev-evil", isDirectory: true)
        try FileManager.default.createDirectory(at: snapshot, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: sibling, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: root) }
        // A real safetensors-shaped file in the sibling.
        let payload = sibling.appendingPathComponent("model.safetensors")
        try Self.writeMinimalSafetensors(to: payload)
        // The index names a plain shard name; the snapshot's entry is a symlink
        // into the sibling directory that shares the prefix.
        let link = snapshot.appendingPathComponent("model.safetensors")
        try FileManager.default.createSymbolicLink(at: link, withDestinationURL: payload)
        let index: [String: Any] = ["weight_map": ["w": "model.safetensors"]]
        try JSONSerialization.data(withJSONObject: index)
            .write(to: snapshot.appendingPathComponent("consolidated.safetensors.index.json"))
        let issues = NemoChonkPreflight.shardIssues(snapshotDir: snapshot)
        XCTAssertTrue(
            issues.contains(where: { $0.contains("resolves outside the snapshot directory") }),
            "\(issues)"
        )
    }

    /// A symlink into the hub's OWN `blobs` directory is the normal hub layout
    /// and is accepted -- including the nested content-addressed store
    /// (`<hub>/blobs/<two hex>/<sha256>`) the repo's blob entries link to.
    func testAShardResolvingIntoTheHubsOwnBlobsDirectoryIsAccepted() throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("NemoChonkPreflight-\(UUID().uuidString)", isDirectory: true)
        let hub = root.appendingPathComponent("hub", isDirectory: true)
        let snapshot = hub.appendingPathComponent("snapshots/rev", isDirectory: true)
        let blobs = hub.appendingPathComponent("blobs", isDirectory: true)
        try FileManager.default.createDirectory(at: snapshot, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: blobs, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: root) }
        let blob = blobs.appendingPathComponent("abc123")
        try Self.writeMinimalSafetensors(to: blob)
        let link = snapshot.appendingPathComponent("model.safetensors")
        try FileManager.default.createSymbolicLink(at: link, withDestinationURL: blob)
        let index: [String: Any] = ["weight_map": ["w": "model.safetensors"]]
        try JSONSerialization.data(withJSONObject: index)
            .write(to: snapshot.appendingPathComponent("consolidated.safetensors.index.json"))
        let issues = NemoChonkPreflight.shardIssues(snapshotDir: snapshot)
        XCTAssertEqual(issues, [], "\(issues)")
    }

    /// The real hub layout: the snapshot symlink goes through the repo's
    /// `blobs` entry to the hub-global content-addressed store at
    /// `<hub>/blobs/<two hex>/<sha256>`. That target is still the hub's own
    /// blob, so it must be accepted; a sibling of the snapshot is not.
    func testAShardResolvingIntoTheHubsGlobalBlobStoreIsAccepted() throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("NemoChonkPreflight-\(UUID().uuidString)", isDirectory: true)
        let hub = root.appendingPathComponent("hub", isDirectory: true)
        let repo = hub.appendingPathComponent(
            "models--mistralai--NemoChonk-Nano-95B-A7B-Preview", isDirectory: true
        )
        let snapshot = repo.appendingPathComponent("snapshots/rev", isDirectory: true)
        let repoBlobs = repo.appendingPathComponent("blobs", isDirectory: true)
        let globalBlobs = hub.appendingPathComponent("blobs/6e", isDirectory: true)
        for dir in [snapshot, repoBlobs, globalBlobs] {
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        }
        addTeardownBlock { try? FileManager.default.removeItem(at: root) }
        let payload = globalBlobs.appendingPathComponent("6e3058")
        try Self.writeMinimalSafetensors(to: payload)
        let repoEntry = repoBlobs.appendingPathComponent("259048")
        try FileManager.default.createSymbolicLink(
            atPath: repoEntry.path, withDestinationPath: "../../blobs/6e/6e3058"
        )
        let link = snapshot.appendingPathComponent("model.safetensors")
        try FileManager.default.createSymbolicLink(
            atPath: link.path, withDestinationPath: "../../blobs/259048"
        )
        let index: [String: Any] = ["weight_map": ["w": "model.safetensors"]]
        try JSONSerialization.data(withJSONObject: index)
            .write(to: snapshot.appendingPathComponent("consolidated.safetensors.index.json"))
        let issues = NemoChonkPreflight.shardIssues(snapshotDir: snapshot)
        XCTAssertEqual(issues, [], "\(issues)")

        // The control: a link to a sibling of the snapshot is still refused.
        let sibling = repo.appendingPathComponent("snapshots/rev-evil", isDirectory: true)
        try FileManager.default.createDirectory(at: sibling, withIntermediateDirectories: true)
        let outside = sibling.appendingPathComponent("model.safetensors")
        try Self.writeMinimalSafetensors(to: outside)
        try FileManager.default.removeItem(at: link)
        try FileManager.default.createSymbolicLink(at: link, withDestinationURL: outside)
        let refused = NemoChonkPreflight.shardIssues(snapshotDir: snapshot)
        XCTAssertTrue(
            refused.contains(where: { $0.contains("resolves outside the snapshot directory") }),
            "\(refused)"
        )
    }

    /// The shard-completeness check runs on the NemoChonk branch itself, BEFORE
    /// an executor is built. It was hoisted into the Inkling 2 branch by
    /// mistake, so no NemoChonk turn ever reached it and a truncated shard
    /// surfaced as a GPU read past the end of a mapped buffer instead of the
    /// named refusal.
    func testATruncatedShardIsRefusedOnTheNemoChonkBranch() throws {
        let published = try publishedSnapshot()
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("NemoChonkTruncated-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: directory) }
        try Data(contentsOf: published.appendingPathComponent("params.json"))
            .write(to: directory.appendingPathComponent("params.json"))
        let index: [String: Any] = ["weight_map": ["w": "shard.safetensors"]]
        try JSONSerialization.data(withJSONObject: index)
            .write(to: directory.appendingPathComponent("consolidated.safetensors.index.json"))
        let header = #"{"w": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}"#
        var truncated = Data()
        var length = UInt64(header.utf8.count)
        withUnsafeBytes(of: &length) { truncated.append(contentsOf: $0) }
        truncated.append(contentsOf: header.utf8)
        let shardURL = directory.appendingPathComponent("shard.safetensors")
        try truncated.write(to: shardURL)

        let bridged = try XCTUnwrap(ModelConfig.nemoChonkBridge(directory))
        let tokenizer = try DynaMoeTokenizer.newTekken(
            tekkenPath: published.appendingPathComponent("tekken.json").path
        )
        let empty = ModelSummary(
            sizeGb: 0, tensorCount: 0, layerCount: 0, maxExpertId: 0,
            shards: [], tensors: [], layers: []
        )
        saveEngineConfiguration()
        CompletionEngine.shared.configure(
            summary: empty, modelConfig: bridged, tokenizer: tokenizer,
            shardBuffers: [:], activeLoadedModelPath: directory.path
        )
        defer { unconfigure() }
        do {
            _ = try CompletionEngine.shared.launchTurn(request())
            XCTFail("a truncated shard must be refused")
        } catch {
            let text = message(error)
            XCTAssertTrue(text.contains("checkpoint is incomplete"), text)
            XCTAssertTrue(text.contains("shard.safetensors"), text)
            XCTAssertTrue(text.contains("Re-download the model"), text)
        }
        XCTAssertFalse(CompletionEngine.shared.isActive)

        // The control: a complete shard passes that check and reaches the
        // catalog validation, which refuses the empty summary under its own
        // name. The shard check is therefore not simply always firing.
        truncated.append(Data(count: 4))
        try truncated.write(to: shardURL)
        do {
            _ = try CompletionEngine.shared.launchTurn(request())
            XCTFail("an empty catalog cannot run a turn")
        } catch {
            let text = message(error)
            XCTAssertFalse(text.contains("checkpoint is incomplete"), text)
            XCTAssertTrue(text.contains("does not match this engine"), text)
        }
        XCTAssertFalse(CompletionEngine.shared.isActive)
    }

    /// `visionTowerIsPresent` reads the SAME index the loader opens, in the
    /// same order: `model.safetensors.index.json` first.
    ///
    /// It used to read only the consolidated spelling, so a snapshot with the
    /// standard HF index name reported "no vision tower" while the loader
    /// opened it fine -- the composer's attachment button was disabled for a
    /// checkpoint that could see.
    func testTheVisionTowerProbeReadsTheLoadersIndexName() throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("NemoChonkPreflight-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: root) }
        // The vision tower's required names for ONE block, in the standard HF
        // index name only.
        var weightMap: [String: String] = [
            "vision_encoder.patch_conv.weight": "model.safetensors",
            "vision_encoder.ln_pre.weight": "model.safetensors",
            "vision_language_adapter.w_in.weight": "model.safetensors",
            "vision_language_adapter.w_out.weight": "model.safetensors",
            "pre_mm_projector_norm.weight": "model.safetensors",
            "patch_merger.merging_layer.weight": "model.safetensors",
        ]
        for leaf in [
            "attention.wq.weight", "attention.wk.weight",
            "attention.wv.weight", "attention.wo.weight",
            "attention_norm.weight", "ffn_norm.weight",
            "feed_forward.w1.weight", "feed_forward.w2.weight",
            "feed_forward.w3.weight",
        ] {
            weightMap["vision_encoder.transformer.layers.0.\(leaf)"] = "model.safetensors"
        }
        let index: [String: Any] = ["weight_map": weightMap]
        try JSONSerialization.data(withJSONObject: index)
            .write(to: root.appendingPathComponent("model.safetensors.index.json"))
        // The index names a shard that exists: a half-finished download has the
        // index before the shard file, and the probe must stay closed then.
        try Data().write(to: root.appendingPathComponent("model.safetensors"))
        XCTAssertTrue(
            NemoChonkPreflight.visionTowerIsPresent(snapshotDir: root, blockCount: 1),
            "the standard HF index name must be read"
        )
        // And the consolidated spelling still works.
        try FileManager.default.removeItem(
            at: root.appendingPathComponent("model.safetensors.index.json")
        )
        try JSONSerialization.data(withJSONObject: index)
            .write(to: root.appendingPathComponent("consolidated.safetensors.index.json"))
        XCTAssertTrue(
            NemoChonkPreflight.visionTowerIsPresent(snapshotDir: root, blockCount: 1)
        )
        // An index whose shard file is missing is not a tower.
        try FileManager.default.removeItem(at: root.appendingPathComponent("model.safetensors"))
        XCTAssertFalse(
            NemoChonkPreflight.visionTowerIsPresent(snapshotDir: root, blockCount: 1),
            "the index alone must not advertise a tower whose shard is missing"
        )
    }

    /// A minimal valid safetensors file: an 8-byte header length, a JSON header
    /// with one tensor, and its bytes.
    static func writeMinimalSafetensors(to url: URL) throws {
        let header = #"{"w": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}"#
        var data = Data()
        var length = UInt64(header.utf8.count)
        withUnsafeBytes(of: &length) { data.append(contentsOf: $0) }
        data.append(contentsOf: header.utf8)
        data.append(Data(count: 4))
        try data.write(to: url)
    }

    // MARK: - The freeze predicate

    func testACompleteCallFreezesAndATruncatedOneDoesNot() {
        let markers = NemoChonkPromptMarkers.familyDefault
        XCTAssertTrue(NemoChonkReply.shouldFreeze(
            "[THINK]plan[/THINK][TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\"}", markers: markers
        ))
        XCTAssertFalse(NemoChonkReply.shouldFreeze(
            "[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Par", markers: markers
        ), "a half-written payload must not stop the turn")
        XCTAssertFalse(NemoChonkReply.shouldFreeze(
            "[THINK]plan[/THINK]no call here", markers: markers
        ))
        XCTAssertFalse(NemoChonkReply.shouldFreeze(
            "[TOOL_CALLS][ARGS]{\"city\": \"Paris\"}", markers: markers
        ), "an empty name is not a call")
        XCTAssertTrue(NemoChonkReply.shouldFreeze(
            "[TOOL_CALLS]a[ARGS]{\"x\": 1}[TOOL_CALLS]b[ARGS]{\"y\": 2}", markers: markers
        ))
    }

    // MARK: - The review at 569ba23

    /// A malformed safetensors tensor entry is reported by name instead of
    /// being skipped as if the shard were complete; both ends of `data_offsets`
    /// are checked, and a missing index is a reported issue rather than nil.
    func testShardIssuesRefusesMalformedTensorEntries() throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("NemoChonkPreflight-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: root) }
        let header = """
        {"no_offsets": {"dtype": "F32", "shape": [1]},
         "short_offsets": {"dtype": "F32", "shape": [1], "data_offsets": [0]},
         "non_numeric": {"dtype": "F32", "shape": [1], "data_offsets": [0, "4"]},
         "negative_start": {"dtype": "F32", "shape": [1], "data_offsets": [-4, 4]},
         "inverted": {"dtype": "F32", "shape": [1], "data_offsets": [4, 0]},
         "good": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}
        """
        var data = Data()
        var length = UInt64(header.utf8.count)
        withUnsafeBytes(of: &length) { data.append(contentsOf: $0) }
        data.append(contentsOf: header.utf8)
        data.append(Data(count: 4))
        try data.write(to: root.appendingPathComponent("shard.safetensors"))
        let index: [String: Any] = ["weight_map": ["good": "shard.safetensors"]]
        try JSONSerialization.data(withJSONObject: index)
            .write(to: root.appendingPathComponent("consolidated.safetensors.index.json"))
        let issues = NemoChonkPreflight.shardIssues(snapshotDir: root)
        for name in ["no_offsets", "short_offsets", "non_numeric", "negative_start", "inverted"] {
            XCTAssertTrue(issues.contains(where: { $0.contains(name) }), "\(name): \(issues)")
        }
        XCTAssertFalse(issues.contains(where: { $0.contains("good") }), "\(issues)")

        let empty = FileManager.default.temporaryDirectory
            .appendingPathComponent("NemoChonkPreflight-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: empty, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: empty) }
        XCTAssertFalse(
            NemoChonkPreflight.shardIssues(snapshotDir: empty).isEmpty,
            "a missing index must be reported, not nil"
        )
    }

    /// The preflight's floor is the last prompt position's own logits, not two
    /// reserved positions: with prompt 99 of context 100 the runner can still
    /// generate one token. A prompt that fills the cache cannot, and an
    /// `Int.min` context is refused rather than trapping.
    func testThePreflightLeavesTheLastPositionUsable() throws {
        XCTAssertEqual(
            try NemoChonkPreflight.check(
                promptTokens: 98, contextLength: 100, requestedReplyTokens: 1
            ), 1
        )
        XCTAssertEqual(
            try NemoChonkPreflight.check(
                promptTokens: 99, contextLength: 100, requestedReplyTokens: 1
            ), 1,
            "the last prompt position's logits are the first draw"
        )
        XCTAssertThrowsError(try NemoChonkPreflight.check(
            promptTokens: 100, contextLength: 100, requestedReplyTokens: 1
        ))
        XCTAssertEqual(
            try NemoChonkPreflight.check(
                promptTokens: 99, contextLength: 100, requestedReplyTokens: 5
            ), 1
        )
        XCTAssertEqual(
            try NemoChonkPreflight.check(
                promptTokens: 99, contextLength: 100, requestedReplyTokens: 0
            ), 0
        )
        XCTAssertThrowsError(try NemoChonkPreflight.check(
            promptTokens: 5, contextLength: Int.min, requestedReplyTokens: 1
        ))
        XCTAssertThrowsError(try NemoChonkPreflight.check(
            promptTokens: 0, contextLength: 100, requestedReplyTokens: 1
        ))
    }

    /// The provisioned rows a turn allocates: the 32,768 floor, grown to hold
    /// the prompt plus its reply, capped by what the budget affords. A cached
    /// graph's own length is kept only while it still fits the budget
    /// (`cached > affordable` is capped at `affordable`).
    func testProvisionedRowsFloorsAt32kAndGrowsWithThePrompt() {
        // A short prompt on a machine whose budget affords the policy ceiling
        // still provisions only the 32,768 floor (671 MB), not 262,144 (5.37 GB).
        XCTAssertEqual(
            NemoChonkContextBudget.provisionedRows(
                promptTokens: 100, requestedReplyTokens: 1_024,
                affordable: 262_144, cached: nil
            ),
            32_768
        )
        // A prompt past the floor grows the cache to hold it plus its reply.
        XCTAssertEqual(
            NemoChonkContextBudget.provisionedRows(
                promptTokens: 43_933, requestedReplyTokens: 8_192,
                affordable: 262_144, cached: nil
            ),
            52_126
        )
        // The budget is still the authority.
        XCTAssertEqual(
            NemoChonkContextBudget.provisionedRows(
                promptTokens: 43_933, requestedReplyTokens: 8_192,
                affordable: 40_000, cached: nil
            ),
            40_000
        )
        XCTAssertEqual(
            NemoChonkContextBudget.provisionedRows(
                promptTokens: 100, requestedReplyTokens: 1_024,
                affordable: 1_000, cached: nil
            ),
            1_000
        )
        // A cached graph larger than the need is kept (it is already allocated
        // and the plan charges it); one smaller than the need grows geometrically.
        XCTAssertEqual(
            NemoChonkContextBudget.provisionedRows(
                promptTokens: 100, requestedReplyTokens: 1_024,
                affordable: 262_144, cached: 32_768
            ),
            32_768
        )
        XCTAssertEqual(
            NemoChonkContextBudget.provisionedRows(
                promptTokens: 40_000, requestedReplyTokens: 1_024,
                affordable: 262_144, cached: 32_768
            ),
            65_536
        )
        XCTAssertEqual(
            NemoChonkContextBudget.provisionedRows(
                promptTokens: 40_000, requestedReplyTokens: 1_024,
                affordable: 50_000, cached: 32_768
            ),
            50_000
        )
        // A huge prompt does not trap on overflow.
        XCTAssertEqual(
            NemoChonkContextBudget.provisionedRows(
                promptTokens: Int.max, requestedReplyTokens: Int.max,
                affordable: 262_144, cached: nil
            ),
            262_144
        )
    }

    /// A cached graph's length is NEVER returned above `affordable`: attaching
    /// an image (charging ~6.2 GiB of decoded vision weights) or lowering the
    /// memory budget mode drops `affordable`, and reusing a 160,000-row graph
    /// when the budget now affords 60,000 would allocate past the KV budget.
    /// The rebuild target is `required` (the floor or the prompt-plus-reply
    /// need), never `affordable` itself: a tiny prompt must not eagerly size
    /// its cache to the whole budget just because an oversized graph was
    /// dropped.
    func testProvisionedRowsNeverReturnsCachedAboveAffordable() {
        // cached (160,000) > required (32,768) and > affordable (60,000).
        // Rebuild at the required floor, not at affordable.
        XCTAssertEqual(
            NemoChonkContextBudget.provisionedRows(
                promptTokens: 1_000, requestedReplyTokens: 1_024,
                affordable: 60_000, cached: 160_000
            ),
            32_768
        )
        // cached above affordable even when the prompt itself is tiny and
        // affordable is below the 32,768 floor.
        XCTAssertEqual(
            NemoChonkContextBudget.provisionedRows(
                promptTokens: 10, requestedReplyTokens: 10,
                affordable: 8_000, cached: 131_072
            ),
            8_000
        )
        // cached > affordable, and the prompt ALSO exceeds affordable. The
        // prompt's own need is capped by affordable.
        XCTAssertEqual(
            NemoChonkContextBudget.provisionedRows(
                promptTokens: 90_000, requestedReplyTokens: 4_096,
                affordable: 60_000, cached: 160_000
            ),
            60_000
        )
        // A prompt whose own need is between the floor and affordable rebuilds
        // at that need, not at affordable and not at the old cached length.
        XCTAssertEqual(
            NemoChonkContextBudget.provisionedRows(
                promptTokens: 40_000, requestedReplyTokens: 1_000,
                affordable: 60_000, cached: 160_000
            ),
            41_001
        )
        // Control: cached <= affordable is still kept when it covers the need.
        XCTAssertEqual(
            NemoChonkContextBudget.provisionedRows(
                promptTokens: 1_000, requestedReplyTokens: 1_024,
                affordable: 200_000, cached: 160_000
            ),
            160_000
        )
    }

    /// The zero-image placeholder check resolves its marker from the config
    /// when the checkpoint publishes a tower, and from the tokenizer's own
    /// `[IMG]` special otherwise (a text-only checkpoint still tokenizes the
    /// literal into that id). The marker cross-check names a tokenizer that
    /// disagrees with `params.json`.
    func testTheImageMarkerResolutionAndTokenizerCrossCheck() throws {
        let snapshot = try publishedSnapshot()
        let config = try publishedConfig()
        let tokenizer = try DynaMoeTokenizer.newTekken(
            tekkenPath: snapshot.appendingPathComponent("tekken.json").path
        )
        let vision = try XCTUnwrap(config.vision)
        XCTAssertEqual(
            CompletionEngine.nemoZeroImageMarker(vision: vision, tokenizer: tokenizer),
            UInt32(vision.imageTokenID)
        )
        // Without a vision config the tokenizer's `[IMG]` special is the id.
        XCTAssertEqual(
            CompletionEngine.nemoZeroImageMarker(vision: nil, tokenizer: tokenizer),
            tokenizer.specialTokenId(
                name: NemoChonkVisionMarkers.familyDefault.imagePlaceholder
            )
        )
        XCTAssertNil(CompletionEngine.nemoChonkMarkerMismatch(
            tokenizer: tokenizer, vision: vision
        ))
        let wrongVision = NemoChonkVisionConfig(
            imageTokenID: vision.imageTokenID + 1,
            imageBreakTokenID: vision.imageBreakTokenID,
            imageEndTokenID: vision.imageEndTokenID,
            intermediateSize: vision.intermediateSize,
            numHiddenLayers: vision.numHiddenLayers,
            numAttentionHeads: vision.numAttentionHeads,
            mmProjectorID: vision.mmProjectorID,
            spatialMergeSize: vision.spatialMergeSize,
            hiddenSize: vision.hiddenSize,
            numChannels: vision.numChannels,
            imageSize: vision.imageSize,
            maxImageSize: vision.maxImageSize,
            patchSize: vision.patchSize,
            ropeTheta: vision.ropeTheta,
            addPreMMProjectorLayerNorm: vision.addPreMMProjectorLayerNorm,
            adapterBias: vision.adapterBias,
            projectorGeluTanhApproximate: vision.projectorGeluTanhApproximate
        )
        let mismatch = try XCTUnwrap(CompletionEngine.nemoChonkMarkerMismatch(
            tokenizer: tokenizer, vision: wrongVision
        ))
        XCTAssertTrue(mismatch.contains("params.json declares"), mismatch)
    }

    /// `dynamoe_nemochonk_device_off` wins over a cached device graph, and the
    /// cache is only usable for the same snapshot at a sufficient context.
    func testTheDeviceOptOutWinsOverACachedDeviceGraph() {
        XCTAssertEqual(
            CompletionEngine.nemoChonkDeviceOffKey, "dynamoe_nemochonk_device_off"
        )
        XCTAssertTrue(CompletionEngine.cachedNemoChonkDeviceIsUsable(
            deviceDisabled: false, cachedPath: "/snap", cachedContextLength: 4096,
            snapshotPath: "/snap", contextLength: 2048
        ))
        XCTAssertFalse(CompletionEngine.cachedNemoChonkDeviceIsUsable(
            deviceDisabled: true, cachedPath: "/snap", cachedContextLength: 4096,
            snapshotPath: "/snap", contextLength: 2048
        ), "the opt-out must beat the cache")
        XCTAssertFalse(CompletionEngine.cachedNemoChonkDeviceIsUsable(
            deviceDisabled: false, cachedPath: "/snap", cachedContextLength: 1024,
            snapshotPath: "/snap", contextLength: 2048
        ))
        XCTAssertFalse(CompletionEngine.cachedNemoChonkDeviceIsUsable(
            deviceDisabled: false, cachedPath: "/other", cachedContextLength: 4096,
            snapshotPath: "/snap", contextLength: 2048
        ))
        XCTAssertFalse(CompletionEngine.cachedNemoChonkDeviceIsUsable(
            deviceDisabled: false, cachedPath: nil, cachedContextLength: 4096,
            snapshotPath: "/snap", contextLength: 2048
        ))
    }

    /// A NemoChonk turn's reasoning may quote the system prompt's worked
    /// `[TOOL_CALLS]` example; that is not a call attempt. A marker in the
    /// answer still is, and an unterminated reasoning block hides everything
    /// after it.
    func testHasToolCallMarkupIgnoresNemoChonkThinking() {
        let markers = NemoChonkPromptMarkers.familyDefault
        let reasoning = markers.beginThink
            + "The prompt shows " + markers.toolCalls + "example_function_name" + markers.args
            + "{\"example_parameter_1\": \"value_1\"} but I do not need a tool."
            + markers.endThink + "4"
        XCTAssertFalse(
            AgentHarness.shared.hasToolCallMarkup(in: reasoning, isNemoChonkModel: true),
            "a [TOOL_CALLS] example inside reasoning is not a call attempt"
        )
        XCTAssertTrue(
            AgentHarness.shared.hasToolCallMarkup(in: reasoning, isNemoChonkModel: false),
            "the unscoped predicate still sees the raw marker"
        )
        XCTAssertTrue(AgentHarness.shared.hasToolCallMarkup(
            in: markers.beginThink + "plan" + markers.endThink
                + markers.toolCalls + "read_file" + markers.args + "{\"path\": \"/tmp/a\"}",
            isNemoChonkModel: true
        ))
        XCTAssertFalse(AgentHarness.shared.hasToolCallMarkup(
            in: markers.beginThink + "still thinking about " + markers.toolCalls + "x"
                + markers.args + "{}",
            isNemoChonkModel: true
        ))
    }
}

// MARK: - The launch branch

extension NemoChonkEngineTests {

    /// Configures the shared engine with the bridged config and an EMPTY
    /// tensor list, so the branch is reached and its catalog validation is what
    /// refuses. Returns the engine that owns the shard mappings.
    private func configureEmptyCatalog(_ snapshot: URL, _ config: ModelConfig) throws -> DynaMoeEngine {
        let engine = try DynaMoeEngine(filePath: snapshot.path)
        let empty = ModelSummary(
            sizeGb: 0, tensorCount: 0, layerCount: 0, maxExpertId: 0,
            shards: [], tensors: [], layers: []
        )
        // The launch guard requires a tokenizer before any family branch runs,
        // and this checkpoint's is `tekken.json`.
        let tokenizer = try DynaMoeTokenizer.newTekken(
            tekkenPath: snapshot.appendingPathComponent("tekken.json").path
        )
        saveEngineConfiguration()
        CompletionEngine.shared.configure(
            summary: empty, modelConfig: config, tokenizer: tokenizer,
            shardBuffers: [:], activeLoadedModelPath: snapshot.path
        )
        return engine
    }

    /// The engine configuration this case found, put back by `unconfigure()`
    /// so a case cannot leave the shared engine unconfigured for whatever runs
    /// next.
    private func saveEngineConfiguration() {
        savedEngineConfiguration = CompletionEngine.shared.configurationSnapshot()
        savedOperatorDefaults = NemoChonkOperatorDefaults.neutralize()
    }

    private func unconfigure() {
        savedOperatorDefaults?()
        savedOperatorDefaults = nil
        if let savedEngineConfiguration {
            CompletionEngine.shared.restoreConfiguration(savedEngineConfiguration)
            self.savedEngineConfiguration = nil
        } else {
            CompletionEngine.shared.configure(
                summary: nil, modelConfig: nil, tokenizer: nil,
                shardBuffers: [:], activeLoadedModelPath: nil
            )
        }
    }

    /// The branch is reachable and ordered before the generic decode loop.
    ///
    /// Before Phase 3 a NemoChonk launch fell through to the generic branch and
    /// died on "Embedding weight tensor not found" -- a fail-closed accident,
    /// not a refusal by name. With the branch in place the refusal names the
    /// family and the catalog, which is the first thing the branch does.
    func testTheLaunchBranchIsReachedBeforeTheGenericLoop() throws {
        let snapshot = try publishedSnapshot()
        let config = try bridgedConfig()
        XCTAssertTrue(config.isNemoChonkModel)
        let engine = try configureEmptyCatalog(snapshot, config)
        defer {
            unconfigure()
            _ = engine
        }
        do {
            _ = try CompletionEngine.shared.launchTurn(request())
            XCTFail("an empty catalog cannot run a turn")
        } catch {
            let text = message(error)
            XCTAssertTrue(text.contains("Mistral 5 Nano"), text)
            XCTAssertTrue(text.contains("does not match this engine"), text)
            XCTAssertFalse(text.contains("Embedding weight tensor not found"), text)
        }
        XCTAssertFalse(CompletionEngine.shared.isActive)
    }

    /// An attachment whose prompt has no `[IMG]` placeholder is refused by
    /// NAME: the picture has nowhere to go. The refusal is a client error, not
    /// a 503, and it happens BEFORE the tower runs.
    ///
    /// (The prompt here is a text-only one, so the placeholder count is 0
    /// against 1 image. A prompt that DOES carry the placeholder is the vision
    /// path's own gate, `NemoChonkVisionTests`.)
    func testAnAttachmentWithoutAPlaceholderIsRefusedByName() throws {
        let snapshot = try publishedSnapshot()
        let config = try bridgedConfig()
        let engine = try configureEmptyCatalog(snapshot, config)
        defer {
            unconfigure()
            _ = engine
        }
        let image = TurnImage(rgb: [UInt8](repeating: 0, count: 12), width: 2, height: 2)
        do {
            _ = try CompletionEngine.shared.launchTurn(request(images: [image]))
            XCTFail("a picture with no placeholder cannot be placed")
        } catch {
            let launchError = try XCTUnwrap(error as? CompletionLaunchError)
            guard case .invalidRequest(let text) = launchError else {
                return XCTFail("expected .invalidRequest, got \(launchError)")
            }
            XCTAssertTrue(text.contains("image placeholder"), text)
            XCTAssertTrue(launchError.isClientError)
        }
        XCTAssertFalse(CompletionEngine.shared.isActive)
    }

    /// A ZERO-IMAGE prompt that spells a literal `[IMG]` is refused by name:
    /// the token would otherwise run as an image position with no tower rows
    /// behind it. `NemoChonkPrompt.escaped` leaves `[IMG]` alone in user text
    /// (a user turn carries its attachments as those markers), so the count
    /// check is what has to refuse it -- and the check used to live only in the
    /// non-empty-image branch, which is exactly the branch this request does
    /// not take.
    func testAZeroImagePromptWithALiteralPlaceholderIsRefusedByName() throws {
        let snapshot = try publishedSnapshot()
        let config = try bridgedConfig()
        let engine = try configureEmptyCatalog(snapshot, config)
        defer {
            unconfigure()
            _ = engine
        }
        // The published checkpoint's `image_token_id` is 10.
        do {
            _ = try CompletionEngine.shared.launchTurn(request(promptTokenIds: [1, 3, 10, 4]))
            XCTFail("a literal [IMG] with no attachment cannot run as an image token")
        } catch {
            let launchError = try XCTUnwrap(error as? CompletionLaunchError)
            guard case .invalidRequest(let text) = launchError else {
                return XCTFail("expected .invalidRequest, got \(launchError)")
            }
            XCTAssertTrue(text.contains("image placeholder"), text)
            XCTAssertTrue(text.contains("no image was attached"), text)
            XCTAssertTrue(launchError.isClientError)
        }
        XCTAssertFalse(CompletionEngine.shared.isActive)
    }

    /// `shardIssues` reports a `weight_map` entry whose shard is not a string
    /// instead of silently dropping it (which made a malformed index read as
    /// `issues: []`).
    func testAShardIssuesReportsANonStringWeightMapEntry() throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("NemoChonkPreflight-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: root) }
        let index: [String: Any] = ["weight_map": ["w": "shard.safetensors", "w2": 123]]
        try JSONSerialization.data(withJSONObject: index)
            .write(to: root.appendingPathComponent("consolidated.safetensors.index.json"))
        let issues = NemoChonkPreflight.shardIssues(snapshotDir: root)
        XCTAssertTrue(issues.contains { $0.contains("w2") }, "\(issues)")
    }

    /// A prompt past the provisioned cache is a CLIENT error, before the
    /// forward is built. The length is the policy ceiling plus one, which no
    /// budget can provision: `affordableContextLength` never answers past the
    /// ceiling, so one position past it is past the provisioned cache whatever
    /// this machine's RAM is.
    func testAPromptPastTheProvisionedCacheIsRefusedAsAClientError() throws {
        let snapshot = try publishedSnapshot()
        let config = try bridgedConfig()
        let engine = try DynaMoeEngine(filePath: snapshot.path)
        let summary = try engine.getSummary()
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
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
        let tokenizer = try DynaMoeTokenizer.newTekken(
            tekkenPath: snapshot.appendingPathComponent("tekken.json").path
        )
        saveEngineConfiguration()
        CompletionEngine.shared.configure(
            summary: segmented, modelConfig: config, tokenizer: tokenizer,
            shardBuffers: buffers, activeLoadedModelPath: snapshot.path
        )
        defer {
            unconfigure()
            _ = engine
        }
        let ceiling = KVCacheProvisioning.policyMaxRows(config: config)
        let tooLong = ceiling + 1
        do {
            _ = try CompletionEngine.shared.launchTurn(
                request(promptTokenIds: [UInt32](repeating: 42, count: tooLong))
            )
            XCTFail("a \(tooLong)-position prompt cannot fit any provisioned cache")
        } catch {
            let launchError = try XCTUnwrap(error as? CompletionLaunchError)
            guard case .promptTooLong(let text) = launchError else {
                return XCTFail("expected .promptTooLong, got \(launchError)")
            }
            XCTAssertTrue(launchError.isClientError)
            XCTAssertTrue(text.contains("positions for this prompt"), text)
            XCTAssertTrue(text.contains("provisioned for"), text)
            XCTAssertTrue(text.contains("reserved"), text)
            XCTAssertTrue(text.contains("\(tooLong)"), text)
            let wire = ServerController.wireLaunchError(error)
            XCTAssertEqual(wire.status.code, 400)
            XCTAssertEqual(wire.code, "context_length_exceeded")
        }
        XCTAssertFalse(CompletionEngine.shared.isActive)
    }
}

// MARK: - The real turn

extension NemoChonkEngineTests {

    /// A real chat turn through `CompletionEngine.launchTurn` on the published
    /// checkpoint -- app order, not a test-only pipeline.
    ///
    /// OPT-IN: the host forward is scalar Swift and costs ~83 s for 16 tokens,
    /// so a turn is minutes. Touch `/tmp/dynamoe_nemochonk_turn` to run it.
    ///
    /// What it asserts is structural, not wording: the turn starts, the first
    /// token is `[THINK]` (id 34, the host-forward gate's own argmax on the
    /// reference prompt), the stream delivers frames and a terminal result, and
    /// the result's prompt ids are the ones the caller sent.
    @MainActor
    func testARealTurnRunsThroughTheEngine() async throws {
        guard FileManager.default.fileExists(atPath: "/tmp/dynamoe_nemochonk_turn") else {
            throw XCTSkip("opt-in: touch /tmp/dynamoe_nemochonk_turn (the host forward is minutes)")
        }
        let snapshot = try publishedSnapshot()
        let config = try bridgedConfig()
        let engine = try DynaMoeEngine(filePath: snapshot.path)
        let indexed = try engine.getSummary()
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let segmented = try InferenceEngine.segmentShardsForMetal(
            indexed, maxBufferLength: UInt64(device.maxBufferLength)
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
        let tokenizer = try DynaMoeTokenizer.newTekken(
            tekkenPath: snapshot.appendingPathComponent("tekken.json").path
        )
        saveEngineConfiguration()
        CompletionEngine.shared.configure(
            summary: segmented, modelConfig: config, tokenizer: tokenizer,
            shardBuffers: buffers, activeLoadedModelPath: snapshot.path
        )
        defer {
            unconfigure()
            _ = engine
        }

        // The reference prompt: the 16-token v15 prefix the host-forward gate
        // ran, whose argmax is 34 = `[THINK]`.
        let promptIds: [UInt32] = [1, 36, 3745, 69242, 1322, 7435, 1719, 1449,
                                   1557, 1418, 34037, 23665, 37, 3, 21424, 4]
        let prompt = try tokenizer.decode(ids: promptIds)
        let request = CompletionTurnRequest(
            promptTokenIds: promptIds,
            formattedPrompt: prompt,
            sessionId: UUID(),
            sampling: TurnSampling(
                temperature: 0, topP: 1, minP: 0, topK: 1,
                repetitionPenalty: 1, maxTokens: 2
            ),
            memory: TurnMemorySettings(
                executionMode: .residentRAM, budgetMode: .unrestricted, kvPrecision: .fp32
            ),
            agentToolsEnabled: false,
            thinkingEnabled: true
        )
        let started = CFAbsoluteTimeGetCurrent()
        let launch = try CompletionEngine.shared.launchTurn(request)
        var frames = 0
        var finished: TurnResult?
        for await event in launch.stream {
            switch event {
            case .frame: frames += 1
            case .finished(let result): finished = result
            case .failedTurn(let failure):
                XCTFail("the turn failed: \(failure.message)")
            default: break
            }
        }
        let result = try XCTUnwrap(finished, "the turn produced no result")
        let seconds = CFAbsoluteTimeGetCurrent() - started
        print("🔎 [nemochonk turn] \(seconds)s, \(result.tokensGenerated) token(s), "
            + "first=\(result.generatedTokenIds.first ?? 0), frames=\(frames)")
        XCTAssertEqual(result.promptTokenIds, promptIds)
        XCTAssertGreaterThan(result.tokensGenerated, 0)
        XCTAssertEqual(
            result.generatedTokenIds.first, 34,
            "the reference prompt's argmax is 34 = [THINK]"
        )
        XCTAssertGreaterThan(frames, 0)
        XCTAssertFalse(CompletionEngine.shared.isActive)
    }
}
