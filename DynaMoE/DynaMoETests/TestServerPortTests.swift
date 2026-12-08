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
            XCTAssertGreaterThan(port, 8787, "\(port) is at or below the app default")
            XCTAssertLessThan(port, 8830, "\(port) is outside the block the suites own")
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
    func testNoTestFileSpellsAServerPortAsALiteral() throws {
        let directory = (#filePath as NSString).deletingLastPathComponent
        let files = try FileManager.default.contentsOfDirectory(atPath: directory)
            .filter { $0.hasSuffix(".swift") }
            // The table declares numbers and this file scans for them; neither is
            // a bind site.
            .filter { $0 != "TestServerPorts.swift" && $0 != "TestServerPortTests.swift" }
        let pattern = try NSRegularExpression(pattern: "\\bport\\s*[:=]\\s*([0-9]{4,5})\\b")
        var offenders: [String] = []
        for file in files {
            guard let text = try? String(contentsOfFile: directory + "/" + file, encoding: .utf8)
            else { continue }
            let range = NSRange(text.startIndex..., in: text)
            pattern.enumerateMatches(in: text, range: range) { match, _, _ in
                guard let match, let found = Range(match.range, in: text) else { return }
                // A commented-out bind site is not a bind site.
                let lineStart = text[text.startIndex..<found.lowerBound].lastIndex(of: "\n")
                    .map { text.index(after: $0) } ?? text.startIndex
                let prefix = text[lineStart..<found.lowerBound]
                    .trimmingCharacters(in: .whitespaces)
                if prefix.hasPrefix("//") { return }
                offenders.append("\(file): \(text[found])")
            }
        }
        XCTAssertTrue(
            offenders.isEmpty,
            "spell these through TestServerPort so they cannot collide: \(offenders)"
        )
    }
}
