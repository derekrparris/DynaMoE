//
//  TestServerPortTests.swift
//  DynaMoE
//
//  Pins the port table. This is the only place a duplicate can be caught: a
//  collision does not fail a run, because a suite that cannot bind skips its
//  server cases and the run reads green, so it has to be refused statically.
//

import XCTest
@testable import DynaMoE

final class TestServerPortTests: XCTestCase {

    /// Three collisions existed before the table did (8795, 8796 and 8798, each
    /// held by an Inkling suite and the published-turn suite), and one file had
    /// two cases on 8793. Nothing failed; the second suite's server cases simply
    /// stopped running whenever the first suite's listener was alive.
    func testNoTwoSuitesShareAPort() {
        let ports = TestServerPort.all
        XCTAssertFalse(ports.isEmpty)
        XCTAssertEqual(
            Set(ports).count,
            ports.count,
            "two entries share a port, so whichever binds second skips its cases: \(ports.sorted())"
        )
    }

    /// 8787 is the app's own default and the operator may have the real server
    /// listening on it, which is why no suite takes it FROM THIS TABLE.
    ///
    /// `ServerControllerSmokeTests` is the one deliberate exception, and it is
    /// not a counter-example to the rule: it does pin 8787, and it saves and
    /// restores both the configured port and the enabled flag around itself, so
    /// the operator's own server is the one that comes back afterwards. Every
    /// other suite takes a number here precisely so that it cannot be the second
    /// binder on a socket somebody else owns.
    func testTheAppDefaultPortIsNotClaimed() {
        XCTAssertFalse(
            TestServerPort.all.contains(8787),
            "8787 belongs to the operator's own server, not to a suite"
        )
    }

    /// The table is small and every entry is a private test socket, so the range
    /// itself is worth pinning: a value copied out of a heap or a service name
    /// would still be unique and still be wrong.
    func testEveryPortIsInTheAllocatedRange() {
        for port in TestServerPort.all {
            XCTAssertTrue(
                TestServerPort.allocatedRange.contains(port),
                "\(port) is outside the block the suites own"
            )
        }
    }

    /// Completeness, read from the table's own source: every `static let` the
    /// enum declares must also appear in `all`.
    ///
    /// The three cases above can only see `all`, so a port that is declared and
    /// used but never LISTED passed every one of them -- and that entry is then
    /// checked neither for a duplicate nor for the range. `all` cannot check
    /// itself, so this reads the declarations out of the file and compares the
    /// two sets.
    func testEveryDeclaredPortIsListed() throws {
        let source = try String(
            contentsOfFile: (#filePath as NSString)
                .deletingLastPathComponent + "/TestServerPorts.swift",
            encoding: .utf8
        )
        func names(_ pattern: String, in text: String) -> [String] {
            guard let regex = try? NSRegularExpression(pattern: pattern) else { return [] }
            let range = NSRange(text.startIndex..., in: text)
            return regex.matches(in: text, range: range).compactMap { match in
                Range(match.range(at: 1), in: text).map { String(text[$0]) }
            }
        }
        let declared = names("static let ([A-Za-z0-9_]+) *=", in: source)
            .filter { $0 != "all" }
        XCTAssertFalse(declared.isEmpty, "the table's declarations could not be read")
        // Only the `all` array's own body, so a name mentioned anywhere else in
        // the file cannot stand in for a listing.
        guard let start = source.range(of: "static let all: [Int] = ["),
              let end = source.range(of: "\n    ]", range: start.upperBound..<source.endIndex)
        else {
            return XCTFail("`static let all: [Int] = [` was not found in TestServerPorts.swift")
        }
        let body = String(source[start.upperBound..<end.lowerBound])
        let listed = names("([A-Za-z0-9_]+)", in: body).filter { declared.contains($0) }
        XCTAssertEqual(
            declared.sorted(), listed.sorted(),
            "a declared port is missing from `all`, so no case can check it"
        )
    }

    /// No test file may spell a server port as a raw literal.
    ///
    /// A hand-written number is invisible to the table, so it can collide with a
    /// real entry and silently delete one suite's coverage -- the exact failure
    /// this registry exists to prevent. Every port site must read a
    /// `TestServerPort` constant, so this scans the sibling sources for a
    /// `port:`/`port =` literal and names any it finds.
    ///
    /// A port also appears where the `port:` spelling never does: inside a URL.
    /// `URL(string: "http://127.0.0.1:8795/health")` in a suite that binds is the
    /// same collision, spelled where the single `\bport\s*[:=]` arm above read
    /// nothing at all. So a second arm matches a loopback `host:port` inside a
    /// URL whose port is in `TestServerPort.allocatedRange`, in EVERY test file
    /// -- not only the ones that already mention `TestServerPort.`, because a
    /// new file binding a raw URL without referencing the table was exactly the
    /// gap that scoping left open. A URL literal in a parsing test
    /// (`https://api.subq.ai:8443`, a cloud profile addressed at
    /// `127.0.0.1:8787`) is an address UNDER TEST and not a listener, so the
    /// range filter keeps those out.
    func testNoTestFileSpellsAServerPortAsALiteral() throws {
        let directory = (#filePath as NSString).deletingLastPathComponent
        let files = try FileManager.default.contentsOfDirectory(atPath: directory)
            .filter { $0.hasSuffix(".swift") }
            // The table declares numbers and this file scans for them; neither is
            // a bind site.
            .filter { $0 != "TestServerPorts.swift" && $0 != "TestServerPortTests.swift" }
        var offenders: [String] = []
        for file in files {
            let text = try String(contentsOfFile: directory + "/" + file, encoding: .utf8)
            offenders += Self.portLiteralOffenders(in: text, fileName: file)
        }
        XCTAssertTrue(
            offenders.isEmpty,
            "spell these through TestServerPort so they cannot collide: \(offenders)"
        )
        // The scanner catches a raw loopback URL in a file that never mentions
        // the table (the gap the old `binds` scope left), and leaves the
        // operator's own 8787 alone.
        let raw = "let url = URL(string: \"http://127.0.0.1:8795/health\")!\n"
        XCTAssertEqual(
            Self.portLiteralOffenders(in: raw, fileName: "NewSuite.swift").count, 1,
            "a raw loopback URL on an allocated port must be flagged"
        )
        let operatorDefault = "let url = URL(string: \"http://127.0.0.1:8787/health\")!\n"
        XCTAssertTrue(
            Self.portLiteralOffenders(in: operatorDefault, fileName: "NewSuite.swift").isEmpty,
            "8787 is the operator's default, not a suite's port"
        )
    }

    /// The literal-port scanner, as a pure function of a file's text so its own
    /// coverage can be asserted without a fixture file.
    static func portLiteralOffenders(in text: String, fileName: String) -> [String] {
        // Arm 1: an argument or assignment named `port`.
        guard let namedPattern = try? NSRegularExpression(
            pattern: "\\bport\\s*[:=]\\s*([0-9]{4,5})\\b"
        ), let urlPattern = try? NSRegularExpression(
            pattern: "(?:127\\.0\\.0\\.1|localhost):([0-9]{4,5})\\b"
        ) else { return [] }
        var offenders: [String] = []
        let range = NSRange(text.startIndex..., in: text)
        func scan(
            _ pattern: NSRegularExpression,
            _ accepts: (NSTextCheckingResult, Range<String.Index>) -> Bool
        ) {
            pattern.enumerateMatches(in: text, range: range) { match, _, _ in
                guard let match, let found = Range(match.range, in: text) else { return }
                // A commented-out bind site is not a bind site.
                let lineStart = text[text.startIndex..<found.lowerBound].lastIndex(of: "\n")
                    .map { text.index(after: $0) } ?? text.startIndex
                let prefix = text[lineStart..<found.lowerBound]
                    .trimmingCharacters(in: .whitespaces)
                if prefix.hasPrefix("//") { return }
                guard accepts(match, found) else { return }
                offenders.append("\(fileName): \(text[found])")
            }
        }
        scan(namedPattern) { _, _ in true }
        scan(urlPattern) { match, _ in
            guard let portRange = Range(match.range(at: 1), in: text),
                  let port = Int(text[portRange]) else { return false }
            return TestServerPort.allocatedRange.contains(port)
        }
        return offenders
    }
}
