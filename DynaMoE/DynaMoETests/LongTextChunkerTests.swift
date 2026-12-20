//
//  LongTextChunkerTests.swift
//  DynaMoE
//
//  Pure-logic coverage for the bounded-height text splitter the transcript uses
//  to keep any single Text view small enough to paint: chunks must bound both
//  line count and character count while reproducing the input exactly.
//

import XCTest
@testable import DynaMoE

final class LongTextChunkerTests: XCTestCase {

    func testEmptyTextProducesNoChunks() {
        XCTAssertEqual(LongTextChunker.chunks(of: ""), [])
    }

    func testShortTextStaysOneChunk() {
        let text = "short\nreasoning block"
        XCTAssertEqual(LongTextChunker.chunks(of: text), [text])
    }

    func testLongTextIsSplitIntoBoundedLineChunks() {
        let lines = (0..<300).map { "line \($0) of the reasoning block" }
        let text = lines.joined(separator: "\n")

        let chunks = LongTextChunker.chunks(of: text)
        XCTAssertGreaterThan(chunks.count, 1)
        for chunk in chunks {
            XCTAssertLessThanOrEqual(chunk.split(separator: "\n", omittingEmptySubsequences: false).count, 120)
        }
        XCTAssertEqual(chunks.joined(separator: "\n"), text)
    }

    func testCharacterBudgetSplitsFewButHugeLines() {
        let line = String(repeating: "x", count: 25_000)
        let chunks = LongTextChunker.chunks(of: line)

        XCTAssertGreaterThan(chunks.count, 1)
        for chunk in chunks {
            XCTAssertLessThanOrEqual(chunk.count, 8000)
        }
        XCTAssertEqual(chunks.joined(), line)
    }

    func testTrailingNewlineSurvivesChunking() {
        let lines = (0..<200).map { "line \($0)" }
        let text = lines.joined(separator: "\n") + "\n"

        let chunks = LongTextChunker.chunks(of: text)
        XCTAssertEqual(chunks.joined(separator: "\n"), text)
    }

    func testChunksRespectDefaultCharacterBudget() {
        let lines = (0..<400).map { "line \($0): " + String(repeating: "y", count: 200) }
        let text = lines.joined(separator: "\n")

        let chunks = LongTextChunker.chunks(of: text)
        for chunk in chunks {
            XCTAssertLessThanOrEqual(chunk.count, 8000)
        }
        XCTAssertEqual(chunks.joined(separator: "\n"), text)
    }

    // MARK: - Parser integration

    func testLongParagraphStaysOneBlockAndIsChunkedAtRenderTime() {
        let text = (0..<300).map { "line \($0)" }.joined(separator: "\n")

        // The renderer chunks the text inside one block; the parser must not
        // split it into sibling blocks, which would add an inter-block gap at
        // every boundary and read as a new paragraph.
        let blocks = parseMarkdownBlocks(text)
        XCTAssertEqual(blocks.count, 1)
        guard case .paragraph(let value) = blocks.first else {
            return XCTFail("expected a paragraph block")
        }
        XCTAssertEqual(value, text)
        XCTAssertTrue(LongTextChunker.isOversized(value))
        XCTAssertGreaterThan(LongTextChunker.chunks(of: value).count, 1)
        XCTAssertEqual(LongTextChunker.chunks(of: value).joined(separator: "\n"), text)
    }

    func testLongBlockquoteStaysOneBlock() {
        let text = (0..<200).map { "> line \($0)" }.joined(separator: "\n")

        let blocks = parseMarkdownBlocks(text)
        XCTAssertEqual(blocks.count, 1)
        guard case .blockquote(let value) = blocks.first else {
            return XCTFail("expected a blockquote block")
        }
        XCTAssertTrue(LongTextChunker.isOversized(value))
        XCTAssertEqual(LongTextChunker.chunks(of: value).joined(separator: "\n"), value)
    }

    func testExactlyAtTheLimitsStaysOneChunk() {
        let lines = (0..<120).map { "line \($0)" }.joined(separator: "\n")
        XCTAssertEqual(LongTextChunker.chunks(of: lines), [lines])
        XCTAssertFalse(LongTextChunker.isOversized(lines))

        let characters = String(repeating: "x", count: 8000)
        XCTAssertEqual(LongTextChunker.chunks(of: characters), [characters])
        XCTAssertFalse(LongTextChunker.isOversized(characters))
    }

    func testOversizedAgreesWithChunkCount() {
        let cases = [
            "",
            "short",
            (0..<120).map { "line \($0)" }.joined(separator: "\n"),
            (0..<121).map { "line \($0)" }.joined(separator: "\n"),
            String(repeating: "x", count: 8000),
            String(repeating: "x", count: 8001),
            String(repeating: "x", count: 40_001),
        ]
        for text in cases {
            XCTAssertEqual(
                LongTextChunker.chunks(of: text).count > 1,
                LongTextChunker.isOversized(text),
                "mismatch for \(text.prefix(20))"
            )
        }
    }

    func testCodeBlockChunkingCoversTheHighlightLimitBoundary() {
        let under = String(repeating: "a", count: 40_000)
        let over = String(repeating: "a", count: 40_001)

        // The highlight limit only decides whether to highlight; the chunk
        // split is already bounded far below it, on both sides of the boundary.
        for text in [under, over] {
            let chunks = LongTextChunker.chunks(of: text)
            XCTAssertGreaterThan(chunks.count, 1)
            XCTAssertTrue(chunks.allSatisfy { $0.count <= 8000 })
            XCTAssertEqual(chunks.joined(), text)
        }
    }

    func testOversizeDetectionCountsBytesRatherThanGraphemes() {
        // Renderers ask this on every body pass, so it must not walk graphemes.
        // Bytes are an upper bound on the character count: non-ASCII text is
        // reported oversized a little earlier, which is the safe direction for a
        // compositor ceiling.
        let text = String(repeating: "字", count: 1_000)
        XCTAssertEqual(text.count, 1_000)
        XCTAssertEqual(text.utf8.count, 3_000)

        XCTAssertFalse(LongTextChunker.isOversized(text, maxLines: 24, maxCharacters: 4_000))
        XCTAssertTrue(LongTextChunker.isOversized(text, maxLines: 24, maxCharacters: 2_000))
    }

    func testShortParagraphStaysOneBlock() {
        let text = "a single\nshort paragraph"

        let blocks = parseMarkdownBlocks(text)
        XCTAssertEqual(blocks.count, 1)
        guard case .paragraph(let value) = blocks.first else {
            return XCTFail("expected a paragraph block")
        }
        XCTAssertEqual(value, text)
    }

    func testRepairPassFixesGluedHeadingWhileStreamingSkipsIt() {
        let raw = "intro text. #### 1. Heading\nbody"

        let settled = parseMarkdownBlocks(raw)
        XCTAssertTrue(settled.contains {
            if case .heading(let level, let text) = $0 { return level == 4 && text.contains("Heading") }
            return false
        })

        let streaming = parseMarkdownBlocks(raw, repairs: false)
        XCTAssertFalse(streaming.contains {
            if case .heading = $0 { return true }
            return false
        })
    }

    func testNonASCIIDigitDoesNotStartANumberedList() {
        // U+0662 ARABIC-INDIC DIGIT TWO: a decimal digit that is not ASCII,
        // which is what the parser's `isASCII` guard has to reject. A
        // superscript like "²" is not a decimal digit at all, so it never
        // reached the guard being tested.
        let blocks = parseMarkdownBlocks("٢. arabic-indic item")
        XCTAssertFalse(blocks.contains {
            if case .listItem = $0 { return true }
            return false
        })
    }
}

// MARK: - Normalizer trigger-guard equivalence

/// The normalizer skips a regex pass when its trigger character is absent.
/// That is only safe when the trigger is a necessary condition for a match, so
/// every sample is normalized both with the guards and with every pass forced
/// to run; the two results must be identical.
final class MarkdownNormalizerGuardTests: XCTestCase {

    private let corpus: [String] = [
        "",
        "plain text with no markdown at all",
        "a sentence. And another one.",
        "a < b and c > d",
        "#not a heading",
        "1.2.3 version numbers",
        "just - a dash",
        "intro text. #### 1. Heading\nbody",
        "## UsingBF16 kernels",
        "formats: - Total 16 bits",
        "computing. 1. Technical details",
        "quantization.This",
        "Title | a | b\n| --- | --- |",
        "| a | b |\n| --- | ---",
        "| a | b |\n|---|---|\n|---|---|",
        "-- Section Name -- |",
        "---## Heading",
        "text• Bullet",
        "a\n\n\n\nb",
        "a || b",
        "<br>line",
        "<p>a</p><div>b</div>",
        "<b>bold</b> and <i>italic</i> and <code>code</code>",
        "<ul><li>one</li><li>two</li></ul>",
        "<span>span</span><sup>2</sup><sub>2</sub>",
        "<script>alert(1)</script>",
        "The `# Tools` heading and `# Subagent Result Delivery Policy` anchor",
        "Use `Array<String>` and `a || b` and `x -> y`.",
        "```swift\nlet x = a || b\n// # Tools\n```",
        "Inline `baz.Quux` and `foo. Bar` and `a - B`.",
        "I write C# code daily.",
        "Stray ` backtick and then `code` here",
        "``code with ` inside`` and `plain`",
        "**bold**\n\n6. **AGENTS.md is gitignored.**",
        "Use `printf(\"a\\nb\")` now",
        "```c\nprintf(\"a\\nb\");\n```",
        "````\nlet x = a || b\n```\nlet y = c || d\n````",
        "Use `a || b\nc || d` here",
        "Use `a || b\n\nc || d` here",
        "```foo```",
        "| a | b |\n| --- | --- |\n| `x || y` | `z` |",
        "a<b and `x` > c and `y`",
        "If a<b, call `foo()` when x>0.",
        "<span title=\"`x`\">hi</span> and `y`",
        "text#### Heading",
        "word### Sub",
        "C# code",
        "x# H",
    ]

    func testTriggerGuardsDoNotChangeNormalization() {
        for sample in corpus {
            for repairs in [true, false] {
                XCTAssertEqual(
                    normalizeMarkdownText(sample, repairs: repairs),
                    normalizeMarkdownText(sample, repairs: repairs, triggerGuards: false),
                    "guard short-circuit changed output for \(sample.debugDescription) (repairs: \(repairs))"
                )
            }
        }
    }
}


/// Code is not markdown. The normalizer's repair passes match characters that
/// are ordinary code syntax (`#`, `-`, `*`, `.`, `||`, `<...>`), so without
/// masking they rewrote code spans and fenced blocks: a backticked `` `# Tools` ``
/// became a heading, `a || b` lost a pipe, and `Array<String>` lost its type
/// arguments. These pin the masking and the cross-line repair fixes.
final class MarkdownCodeProtectionTests: XCTestCase {

    func testBacktickedHeadingIsNotSplitIntoAHeading() {
        let raw = "The `# Tools` heading and `# Subagent Result Delivery Policy` anchor"
        XCTAssertEqual(normalizeMarkdownText(raw), raw)
        let blocks = parseMarkdownBlocks(raw)
        XCTAssertEqual(blocks.count, 1)
        guard case .paragraph(let text) = blocks.first else {
            return XCTFail("expected one paragraph, got \(blocks)")
        }
        XCTAssertEqual(text, raw)
    }

    func testCodeSpanKeepsItsAngleBracketsAndPipes() {
        let raw = "Use `Array<String>` and `a || b` and `x -> y`."
        XCTAssertEqual(normalizeMarkdownText(raw), raw)
    }

    func testFencedCodeBlockIsVerbatim() {
        let raw = "```swift\nlet x = a || b\n// # Tools\nlet y = Array<String>()\n```"
        XCTAssertEqual(normalizeMarkdownText(raw), raw)
        let blocks = parseMarkdownBlocks(raw)
        XCTAssertEqual(blocks.count, 1)
        guard case .codeBlock(let language, let code) = blocks.first else {
            return XCTFail("expected one code block, got \(blocks)")
        }
        XCTAssertEqual(language, "swift")
        XCTAssertEqual(code, "let x = a || b\n// # Tools\nlet y = Array<String>()")
    }

    func testCodeSpanKeepsSentenceGlueAndListMarkers() {
        let raw = "Inline `baz.Quux` and `foo. Bar` and `a - B`."
        XCTAssertEqual(normalizeMarkdownText(raw), raw)
    }

    func testHashInsideAWordIsNotAHeading() {
        XCTAssertEqual(normalizeMarkdownText("I write C# code daily."), "I write C# code daily.")
        XCTAssertEqual(normalizeMarkdownText("F# is fun"), "F# is fun")
    }

    func testGluedHeadingRepairStillWorks() {
        XCTAssertEqual(
            normalizeMarkdownText("intro text. #### 1. Heading\nbody"),
            "intro text.\n\n#### 1. Heading\nbody"
        )
        XCTAssertEqual(
            normalizeMarkdownText("text #### Heading"),
            "text\n\n#### Heading"
        )
    }

    func testInlineListRepairDoesNotCrossALineBreak() {
        // The old pattern's `\s*` matched the blank line between the bold
        // paragraph and the numbered item, eating a `*` and turning the item
        // into a bullet.
        let raw = "**bold**\n\n6. **AGENTS.md is gitignored.**"
        XCTAssertEqual(normalizeMarkdownText(raw), raw)
    }

    func testTitleTableRepairDoesNotCrossALineBreak() {
        // A prose line followed by a table is not a title stuck to a header:
        // the old pattern's `\s*` matched the blank line between them and
        // turned the prose into a `###` heading.
        let raw = "Some prose\n\n| a | b |\n| --- | --- |"
        let blocks = parseMarkdownBlocks(raw)
        XCTAssertFalse(blocks.contains {
            if case .heading = $0 { return true }
            return false
        }, "prose before a table must not become a heading: \(blocks)")
    }

    func testTitleTableRepairStillWorksOnOneLine() {
        let blocks = parseMarkdownBlocks("Title | a | b\n| --- | --- |")
        XCTAssertTrue(blocks.contains {
            if case .heading(let level, let text) = $0 { return level == 3 && text == "Title" }
            return false
        }, "expected the stuck title to become a heading: \(blocks)")
    }

    func testInlineListRepairStillWorksOnOneLine() {
        XCTAssertEqual(
            normalizeMarkdownText("formats: - Total 16 bits"),
            "formats:\n\n- Total 16 bits"
        )
    }

    func testUnclosedBacktickIsLiteralText() {
        let raw = "Stray ` backtick and then `code` here"
        XCTAssertEqual(normalizeMarkdownText(raw), raw)
    }

    func testDoubleBacktickSpanIsProtected() {
        let raw = "``code with ` inside`` and `plain`"
        XCTAssertEqual(normalizeMarkdownText(raw), raw)
    }

    func testMaskRoundTripsEveryShape() {
        let samples = [
            "",
            "plain text",
            "`inline`",
            "```\nfenced\n```",
            "```\nunclosed fence\n# Tools\n",
            "text before\n```\ncode\n```\ntext after",
            "a `b` c `d` e",
            "``a ` b``",
        ]
        for sample in samples {
            let mask = MarkdownCodeMask.masking(sample)
            XCTAssertEqual(mask.restoring(mask.masked), sample, "round trip failed for \(sample.debugDescription)")
        }
    }

    func testProseBeforeAnUnclosedFenceIsNotDuplicated() {
        // An opening fence masks the plain run before it and then, when the
        // fence never closes, the tail of `masking` used to mask that same
        // run again — emitting the whole prefix a second time. A streaming
        // answer that ends inside a fence hits this on every UI update.
        let samples = [
            "hello world\n```\nf",
            "`a`\n```\nf",
            "prose with a `span` in it\n\n```swift\nlet x = 1",
            "line one\nline two\n```",
            "````\nunclosed\n```\n# H\n",
        ]
        for sample in samples {
            let mask = MarkdownCodeMask.masking(sample)
            XCTAssertEqual(
                mask.restoring(mask.masked),
                sample,
                "round trip duplicated the prefix for \(sample.debugDescription)"
            )
            XCTAssertEqual(
                normalizeMarkdownText(sample),
                sample,
                "normalizer duplicated the prefix for \(sample.debugDescription)"
            )
        }
    }

    func testUnclosedFenceKeepsItsProsePrefixExactlyOnce() {
        // The masked form pins the shape directly: the prose before the fence
        // appears once, then the placeholder stands in for the whole fence.
        let raw = "hello world\n```\nf"
        let mask = MarkdownCodeMask.masking(raw)
        XCTAssertEqual(mask.regions, ["```\nf"])
        XCTAssertEqual(mask.masked, "hello world\n\(mask.placeholder)")
    }

    func testMaskPlaceholderAvoidsTextThatAlreadyUsesPrivateUseCharacters() {
        let raw = "text \u{E000} and `code`"
        let mask = MarkdownCodeMask.masking(raw)
        XCTAssertNotEqual(mask.placeholder, "\u{E000}")
        XCTAssertEqual(mask.restoring(mask.masked), raw)
    }

    func testEscapedNewlineInsideACodeSpanIsNotExpanded() {
        // The literal `\n` unescape runs after the mask, so a code span that
        // quotes an escape sequence keeps the two characters. Expanding it
        // split the span across three lines, and the orphaned `#]` at the
        // start of one of them became a heading.
        let raw = "Use `printf(\"a\\nb\")` now"
        XCTAssertEqual(normalizeMarkdownText(raw), raw)
        let blocks = parseMarkdownBlocks(raw)
        XCTAssertEqual(blocks.count, 1)
        guard case .paragraph(let text) = blocks.first else {
            return XCTFail("expected one paragraph, got \(blocks)")
        }
        XCTAssertEqual(text, raw)
    }

    func testEscapedNewlineInsideAFenceIsNotExpanded() {
        let raw = "```c\nprintf(\"a\\nb\");\n```"
        XCTAssertEqual(normalizeMarkdownText(raw), raw)
        guard case .codeBlock(_, let code) = parseMarkdownBlocks(raw).first else {
            return XCTFail("expected one code block")
        }
        XCTAssertEqual(code, "printf(\"a\\nb\");")
    }

    func testEscapedNewlineInProseStillExpands() {
        XCTAssertEqual(normalizeMarkdownText("line1\\nline2"), "line1\nline2")
    }

    func testFenceLongerThanThreeBackticksClosesOnItsOwnLength() {
        // A four-backtick fence wrapping a three-backtick line: the inner
        // fence is content, not the closer.
        let raw = "````\nlet x = a || b\n```\nlet y = c || d\n````"
        XCTAssertEqual(normalizeMarkdownText(raw), raw)
        guard case .codeBlock(_, let code) = parseMarkdownBlocks(raw).first else {
            return XCTFail("expected one code block")
        }
        XCTAssertEqual(code, "let x = a || b\n```\nlet y = c || d")
    }

    func testLineOfBackticksIsNotAnUnclosedFence() {
        // An info string may not contain a backtick, so this is a paragraph
        // rather than a fence that swallows the rest of the answer.
        XCTAssertEqual(normalizeMarkdownText("```foo```"), "```foo```")
        let blocks = parseMarkdownBlocks("```foo```\n# Heading")
        guard case .paragraph = blocks.first else {
            return XCTFail("expected a paragraph, got \(blocks)")
        }
        XCTAssertEqual(blocks.count, 2, "the heading after it must survive: \(blocks)")
    }

    func testInlineSpanMayCrossALineBreak() {
        let raw = "Use `a || b\nc || d` here"
        XCTAssertEqual(normalizeMarkdownText(raw), raw)
        guard case .paragraph(let text) = parseMarkdownBlocks(raw).first else {
            return XCTFail("expected one paragraph")
        }
        XCTAssertEqual(text, raw)
    }

    func testInlineSpanDoesNotCrossABlankLine() {
        // A backtick with no closer before the blank line is literal text, so
        // the two halves are ordinary prose and are repaired as such.
        XCTAssertEqual(
            normalizeMarkdownText("Use `a || b\n\nc || d` here"),
            "Use `a | b\n\nc | d` here"
        )
    }

    func testCodeSpanInsideATableRowKeepsItsPipes() {
        let raw = "| a | b |\n| --- | --- |\n| `x || y` | `z` |"
        XCTAssertEqual(normalizeMarkdownText(raw), raw)
    }

    func testMaskRoundTripsAcrossLineBreaksAndFenceLengths() {
        let samples = [
            "````\nlet x = a || b\n```\nlet y = c || d\n````",
            "Use `a || b\nc || d` here",
            "Use `a || b\n\nc || d` here",
            "```foo```",
            "````\nunclosed\n```\n# H\n",
            "hello world\n```\nf",
            "`a`\n```\nf",
            "`a`\n`b`",
            "text `a`\nmore",
            "| a | b |\n| --- | --- |\n| `x || y` | `z` |",
        ]
        for sample in samples {
            let mask = MarkdownCodeMask.masking(sample)
            XCTAssertEqual(mask.restoring(mask.masked), sample, "round trip failed for \(sample.debugDescription)")
        }
    }

    // MARK: - Placeholder survival

    /// Every code region the mask recorded must still appear in the output, in
    /// order. The round-trip tests above only exercise `restoring` on the mask
    /// itself; they never run the normalization passes, so they cannot catch a
    /// pass that swallows a placeholder.
    private func assertRegionsSurvive(_ raw: String, file: StaticString = #filePath, line: UInt = #line) {
        let mask = MarkdownCodeMask.masking(raw)
        let out = normalizeMarkdownText(raw)
        XCTAssertFalse(out.contains(mask.placeholder), "placeholder leaked for \(raw.debugDescription)", file: file, line: line)
        var searchFrom = out.startIndex
        for region in mask.regions {
            guard let found = out.range(of: region, range: searchFrom..<out.endIndex) else {
                XCTFail("code region \(region.debugDescription) lost or reordered for \(raw.debugDescription) -> \(out.debugDescription)", file: file, line: line)
                return
            }
            searchFrom = found.upperBound
        }
    }

    func testHTMLPassesDoNotSwallowThePlaceholder() {
        // `[^>]*` in the HTML tag patterns used to match the placeholder, so a
        // `<` + letter before a code span and any `>` after it read as one tag
        // and ate the placeholder. `restoring` is positional, so every later
        // region then took the wrong code.
        let samples = [
            "a<b and `x` > c and `y`",
            "If a<b, call `foo()` when x>0.",
            "if n<m then `k` > 0",
            "Use `x` when a<b, and `y` when c>d, then `z`.",
            "<span title=\"`x`\">hi</span> and `y`",
            "<a href=\"`url`\">link</a> and `y`",
            "<b class=\"`c`\">bold</b> and `y`",
            "Use <T> here\n\n```swift\nlet x = 1\n```\n\nand `bar()`",
        ]
        for sample in samples {
            assertRegionsSurvive(sample)
        }
    }

    func testCodeSpanIsNotRewrittenByAStrayAngleBracket() {
        // The prose around the span is ordinary text; the span itself must
        // come back byte-identical.
        XCTAssertEqual(
            normalizeMarkdownText("a<b and `x` > c and `y`"),
            "a<b and `x` > c and `y`"
        )
        XCTAssertEqual(
            normalizeMarkdownText("If a<b, call `foo()` when x>0."),
            "If a<b, call `foo()` when x>0."
        )
    }

    func testNoRegionIsLostOrReorderedAcrossAShapeCorpus() {
        // A small cross-product of the shapes that interact with the mask:
        // angle brackets, HTML tags, code spans, and bare backtick runs.
        let pieces = [
            "a<b", "c>d", "<T>", "<span title=\"`x`\">hi</span>", "`x`", "`y`",
            "plain", "n<m", "k>0", "<b>bold</b>", "`foo()`", "> 0", "<div>", "`",
        ]
        for a in pieces {
            for b in pieces {
                for c in pieces {
                    assertRegionsSurvive("\(a) \(b) \(c)")
                }
            }
        }
    }

    // MARK: - Glued heading repair

    func testGluedHeadingWithoutASpaceIsRepaired() {
        // The repair's own comment is "embedded in paragraph or missing
        // space". A run of two or more hashes glued to a word is a heading.
        XCTAssertEqual(normalizeMarkdownText("text#### Heading"), "text\n\n#### Heading")
        XCTAssertEqual(normalizeMarkdownText("word### Sub"), "word\n\n### Sub")
        XCTAssertEqual(normalizeMarkdownText("foo## Bar"), "foo\n\n## Bar")
        XCTAssertEqual(normalizeMarkdownText("a## H"), "a\n\n## H")
        XCTAssertEqual(normalizeMarkdownText("text,#### H"), "text,\n\n#### H")
    }

    func testSingleHashGluedToAWordIsNotAHeading() {
        // `C#` and `F#` are language names, not headings; a single hash glued
        // to a word is left alone.
        XCTAssertEqual(normalizeMarkdownText("C# code"), "C# code")
        XCTAssertEqual(normalizeMarkdownText("I write C# code daily."), "I write C# code daily.")
        XCTAssertEqual(normalizeMarkdownText("F# is fun"), "F# is fun")
        XCTAssertEqual(normalizeMarkdownText("x# H"), "x# H")
    }

    // MARK: - Mask cost

    func testLongTableOfBacktickRunsRoundTrips() {
        // A table of backtick runs of every length, each row a new line with
        // no blank line between them. This is the shape that made the closer
        // lookup quadratic (a rescan to the end of the text per unclosed run);
        // the mask now indexes the runs by length. This asserts the round trip
        // on that shape — the cost itself was measured out of band.
        var table = "| count | run |\n| --- | --- |\n"
        for i in 1...200 {
            table += "| \(i) | \(String(repeating: "`", count: i)) |\n"
        }
        let mask = MarkdownCodeMask.masking(table)
        XCTAssertEqual(mask.restoring(mask.masked), table)
    }
}
