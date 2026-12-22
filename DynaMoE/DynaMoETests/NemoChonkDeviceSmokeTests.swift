import XCTest
import Metal
@testable import DynaMoE

final class NemoChonkDeviceSmokeTests: XCTestCase {
    func testOneDeviceToken() throws {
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
        let library = device.makeDefaultLibrary()!
        let queue = device.makeCommandQueue()!
        let segmented = try InferenceEngine.segmentShardsForMetal(summary, maxBufferLength: UInt64(device.maxBufferLength))
        var buffers: [UInt32: MTLBuffer] = [:]
        for shard in segmented.shards {
            let length = Int(shard.length)
            guard length > 0, length <= Int(device.maxBufferLength),
                  let pointer = UnsafeMutableRawPointer(bitPattern: UInt(shard.baseAddress)),
                  let buffer = device.makeBuffer(bytesNoCopy: pointer, length: length, options: .storageModeShared, deallocator: nil) else { continue }
            buffers[shard.index] = buffer
        }
        print("SMOKE: building forward")
        let forward = try NemoChonkMetalForward(
            config: config, catalog: catalog, shardBuffers: buffers,
            device: device, commandQueue: queue, library: library, maxPositions: 64
        )
        print("SMOKE: built; running token")
        let logits: [Float]
        do {
            logits = try forward.forwardToken(1, position: 0)
        } catch {
            print("SMOKE: forwardToken threw: \(error)")
            throw error
        }
        print("SMOKE: token 0 done, argmax \(logits.enumerated().max(by: { $0.element < $1.element })!.offset)")
        let logits2 = try forward.forwardToken(36, position: 1)
        print("SMOKE: token 1 done, argmax \(logits2.enumerated().max(by: { $0.element < $1.element })!.offset)")
        _ = engine
    }
}
