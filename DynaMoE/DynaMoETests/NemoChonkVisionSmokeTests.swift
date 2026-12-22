import XCTest
import Metal
@testable import DynaMoE

final class NemoChonkVisionSmokeTests: XCTestCase {
    func testTheTowerEncodesARedSquare() throws {
        guard FileManager.default.fileExists(atPath: "/tmp/dynamoe_nemochonk_tool_turn") else {
            throw XCTSkip("opt-in")
        }
        let hub = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(".cache/huggingface/hub/models--mistralai--NemoChonk-Nano-95B-A7B-Preview/snapshots")
        let entries = try FileManager.default.contentsOfDirectory(at: hub, includingPropertiesForKeys: nil)
        let snapshot = entries.sorted(by: { $0.lastPathComponent < $1.lastPathComponent })
            .first(where: { FileManager.default.fileExists(atPath: $0.appendingPathComponent("params.json").path) })!
        let engine = try DynaMoeEngine(filePath: snapshot.path)
        let summary = try engine.getSummary()
        let config = try NemoChonkConfig.decode(contentsOf: snapshot.appendingPathComponent("params.json"))
        let catalog = NemoChonkWeightCatalog(metadata: summary.tensors)
        let device = MTLCreateSystemDefaultDevice()!
        let segmented = try InferenceEngine.segmentShardsForMetal(summary, maxBufferLength: UInt64(device.maxBufferLength))
        var buffers: [UInt32: MTLBuffer] = [:]
        for shard in segmented.shards {
            let length = Int(shard.length)
            guard length > 0, length <= Int(device.maxBufferLength),
                  let pointer = UnsafeMutableRawPointer(bitPattern: UInt(shard.baseAddress)),
                  let buffer = device.makeBuffer(bytesNoCopy: pointer, length: length, options: .storageModeShared, deallocator: nil) else { continue }
            buffers[shard.index] = buffer
        }
        let source = NemoChonkSnapshotWeights(config: config, catalog: catalog, shardBuffers: buffers)
        let spec = try XCTUnwrap(config.vision)
        let tower = NemoChonkVisionTower(config: spec, weights: source, textNormEps: config.normEps)
        // A 28x28 red square: 1x1 token grid, 4 patches.
        var rgb = [UInt8](repeating: 0, count: 28 * 28 * 3)
        for i in stride(from: 0, to: rgb.count, by: 3) { rgb[i] = 255 }
        let image = NemoChonkVisionPixels.RGB(rgb: rgb, width: 28, height: 28)
        let started = CFAbsoluteTimeGetCurrent()
        let patches = try NemoChonkVisionPixels.patches(from: image)
        print("SMOKE: grid \(patches.grid.tokenRows)x\(patches.grid.tokenColumns), \(patches.values.count) patches")
        let rows = try tower.encode(patches: patches.values, grid: patches.grid)
        let elapsed = CFAbsoluteTimeGetCurrent() - started
        print("SMOKE: encoded \(rows.count) rows of \(rows[0].count) in \(String(format: "%.2f", elapsed)) s")
        print("SMOKE: row0 first 8: \(rows[0].prefix(8))")
        var finite = true
        var maxAbs: Float = 0
        for row in rows { for v in row { if !v.isFinite { finite = false }; maxAbs = max(maxAbs, abs(v)) } }
        print("SMOKE: finite \(finite), maxAbs \(maxAbs)")
        XCTAssertTrue(finite)
        XCTAssertEqual(rows.count, 1)
        XCTAssertEqual(rows[0].count, 3072)
        _ = engine
    }
}
