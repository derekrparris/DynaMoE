import XCTest
@testable import DynaMoE

final class NemoChonkImageTokenTests: XCTestCase {
    /// The NemoChonk snapshot when this machine has it, else a skip.
    ///
    /// This case used to force-unwrap the snapshot lookup, so it crashed on a
    /// clean checkout instead of skipping like every other published-checkpoint
    /// case in this family.
    private func snapshot() throws -> URL {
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
                FileManager.default.fileExists(atPath: $0.appendingPathComponent("tekken.json").path)
            }) else {
            throw XCTSkip("the NemoChonk snapshot is not downloaded")
        }
        return snapshot
    }

    func testTheMarkerTokenizesToTheImageToken() throws {
        let snapshot = try snapshot()
        let tokenizer = try DynaMoeTokenizer.newTekken(
            tekkenPath: snapshot.appendingPathComponent("tekken.json").path
        )
        XCTAssertEqual(tokenizer.specialTokenId(name: "[IMG]"), 10)
        XCTAssertEqual(tokenizer.specialTokenId(name: "[IMG_BREAK]"), 12)
        XCTAssertEqual(tokenizer.specialTokenId(name: "[IMG_END]"), 13)
        XCTAssertEqual(tokenizer.specialTokenId(name: "[INST]"), 3)
        XCTAssertEqual(tokenizer.specialTokenId(name: "[THINK]"), 34)
        let text = "<s>[INST][IMG]\nDescribe this.[/INST]"
        let ids = try tokenizer.encode(text: text)
        XCTAssertEqual(ids.first, 1, "the prompt opens with BOS")
        XCTAssertTrue(ids.contains(10), "the [IMG] marker must tokenize to 10")
        XCTAssertTrue(ids.contains(3), "the [INST] marker must tokenize to 3")
    }
}
