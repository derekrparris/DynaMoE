import XCTest
@testable import DynaMoE

final class NemoChonkImageTokenTests: XCTestCase {
    func testTheMarkerTokenizesToTheImageToken() throws {
        let hub = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(".cache/huggingface/hub/models--mistralai--NemoChonk-Nano-95B-A7B-Preview/snapshots")
        let entries = try FileManager.default.contentsOfDirectory(at: hub, includingPropertiesForKeys: nil)
        let snapshot = entries.sorted(by: { $0.lastPathComponent < $1.lastPathComponent })
            .first(where: { FileManager.default.fileExists(atPath: $0.appendingPathComponent("params.json").path) })!
        let tokenizer = try DynaMoeTokenizer.newTekken(
            tekkenPath: snapshot.appendingPathComponent("tekken.json").path
        )
        for name in ["[IMG]", "[IMG_BREAK]", "[IMG_END]", "[INST]", "[THINK]"] {
            print("TOK \(name) -> \(String(describing: tokenizer.specialTokenId(name: name)))")
        }
        let text = "<s>[INST][IMG]\nDescribe this.[/INST]"
        let ids = try tokenizer.encode(text: text)
        print("TOK ids: \(ids)")
        XCTAssertTrue(ids.contains(10), "the [IMG] marker must tokenize to 10")
    }
}
