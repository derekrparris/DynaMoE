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
    /// listening on it, which is why `ServerControllerSmokeTests` saves and
    /// restores whatever is configured there instead of pinning a number.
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
}
