//
//  ShellRunHTMLOutputTests.swift
//  DynaMoE
//
//  Coverage for shell_run's HTML-to-plain-text conversion. The conversion is
//  lossy, so it must only fire on a full HTML document that would otherwise be
//  truncated, and only when the caller did not ask for raw output.
//

import XCTest
@testable import DynaMoE

@MainActor
final class ShellRunHTMLOutputTests: XCTestCase {

    private func largeHTMLDocument() -> String {
        let body = String(repeating: "<div><p>Alpha beta &amp; gamma</p></div>\n", count: 80)
        return "<!doctype html><html><head><script>var x = 1;</script></head><body>\(body)</body></html>"
    }

    func testLooksLikeHTMLRequiresDocumentMarkers() {
        XCTAssertTrue(AgentHarness.looksLikeHTML("<!DOCTYPE HTML><html><body>x</body></html>"))
        XCTAssertTrue(AgentHarness.looksLikeHTML("<html lang=\"en\"><body>x</body></html>"))
        XCTAssertTrue(AgentHarness.looksLikeHTML("<body class=\"main\">x</body>"))
        XCTAssertFalse(AgentHarness.looksLikeHTML("<?xml version=\"1.0\"?><html><body>x</body></html>"))
        XCTAssertFalse(AgentHarness.looksLikeHTML("{\"status\": \"success\", \"tool\": \"shell_run\"}"))
        XCTAssertFalse(AgentHarness.looksLikeHTML("plain shell output\nwith two lines"))
    }

    func testLooksLikeHTMLIgnoresHTMLFragmentsAndTemplates() {
        // A template or fragment with plenty of tags but no document marker is
        // the inspection case: stripping it silently loses markup the model asked
        // to see.
        let fragment = String(repeating: "<div class=\"row\"><span>value</span></div>\n", count: 80)
        XCTAssertGreaterThan(fragment.utf8.count, 2048)
        XCTAssertFalse(AgentHarness.looksLikeHTML(fragment))
    }

    func testHTMLToPlainTextDropsMarkupAndDecodesEntities() {
        let html = """
        <!doctype html><html><head><title>T</title><style>.x{color:red}</style></head><body><nav><a href="/">Menu</a></nav><p>Hello &amp; welcome &#65;.</p><script>alert(1)</script></body></html>
        """
        let text = AgentHarness.htmlToPlainText(html)
        XCTAssertTrue(text.contains("Hello & welcome A."))
        XCTAssertFalse(text.contains("<p>"))
        XCTAssertFalse(text.contains("alert(1)"))
        XCTAssertFalse(text.contains("color:red"))
    }

    func testShellStdoutForModelLeavesOutputWithinBudgetUntouched() {
        let html = largeHTMLDocument()
        XCTAssertGreaterThan(html.utf8.count, 2048)
        XCTAssertEqual(AgentHarness.shellStdoutForModel(html, maxOutputLength: 100_000, raw: false), html)
        XCTAssertEqual(AgentHarness.shellStdoutForModel(html, maxOutputLength: html.utf8.count + 1, raw: false), html)
    }

    func testShellStdoutForModelConvertsLargeHTMLOnlyWhenOverBudget() {
        let html = largeHTMLDocument()
        let converted = AgentHarness.shellStdoutForModel(html, maxOutputLength: 2000, raw: false)
        XCTAssertTrue(converted.hasPrefix("[HTML converted to plain text:"))
        XCTAssertTrue(converted.contains("raw: true"))
        XCTAssertTrue(converted.contains("Alpha beta & gamma"))
        XCTAssertFalse(converted.contains("<div>"))
    }

    func testShellStdoutForModelConvertsBelowTheOldMinimumWhenTheBudgetIsSmaller() {
        // A full document smaller than the old 2048-byte floor still converts
        // when the output budget itself is what would truncate it.
        let html = "<!doctype html><html><body>"
            + String(repeating: "<p>alpha beta gamma</p>", count: 40)
            + "</body></html>"
        XCTAssertGreaterThan(html.utf8.count, 500)
        XCTAssertLessThan(html.utf8.count, 2048)
        let converted = AgentHarness.shellStdoutForModel(html, maxOutputLength: 500, raw: false)
        XCTAssertTrue(converted.hasPrefix("[HTML converted to plain text:"))
    }

    func testShellStdoutForModelRawBypassesConversion() {
        let html = largeHTMLDocument()
        let output = AgentHarness.shellStdoutForModel(html, maxOutputLength: 2000, raw: true)
        XCTAssertEqual(output, html)
    }

    func testShellStdoutForModelLeavesNonHTMLAndFragmentsUntouched() {
        let plain = String(repeating: "ordinary output line\n", count: 200)
        XCTAssertGreaterThan(plain.utf8.count, 2048)
        XCTAssertEqual(AgentHarness.shellStdoutForModel(plain, maxOutputLength: 2000, raw: false), plain)

        let fragment = String(repeating: "<div class=\"row\"><span>value</span></div>\n", count: 80)
        XCTAssertGreaterThan(fragment.utf8.count, 2048)
        XCTAssertEqual(AgentHarness.shellStdoutForModel(fragment, maxOutputLength: 2000, raw: false), fragment)
    }

    func testShellRunToolHonorsRawArgument() async throws {
        let html = largeHTMLDocument()
        let path = NSTemporaryDirectory() + "shell_html_output_\(UUID().uuidString).html"
        try html.write(toFile: path, atomically: true, encoding: .utf8)
        defer { try? FileManager.default.removeItem(atPath: path) }

        let tool = ShellRunTool()
        let rawResult = try await tool.execute(
            arguments: ["command": "cat '\(path)'", "raw": true],
            workingDirectory: nil,
            maxOutputLength: 2000
        )
        XCTAssertTrue(rawResult.stdout?.contains("<!doctype html><html><head><script>var x = 1;</script>") == true)
        XCTAssertFalse(rawResult.resultJSON.contains("HTML converted to plain text"))

        let convertedResult = try await tool.execute(
            arguments: ["command": "cat '\(path)'"],
            workingDirectory: nil,
            maxOutputLength: 2000
        )
        XCTAssertTrue(convertedResult.resultJSON.contains("HTML converted to plain text"))
        XCTAssertTrue(convertedResult.resultJSON.contains("raw: true"))
    }

    func testShellRunToolDefinitionIncludesRawBooleanParameter() throws {
        let data = try JSONEncoder().encode(ShellRunTool().definition)
        let obj = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
        let function = try XCTUnwrap(obj["function"] as? [String: Any])
        let parameters = try XCTUnwrap(function["parameters"] as? [String: Any])
        let properties = try XCTUnwrap(parameters["properties"] as? [String: Any])
        let raw = try XCTUnwrap(properties["raw"] as? [String: Any])
        XCTAssertEqual(raw["type"] as? String, "boolean")
    }
}
