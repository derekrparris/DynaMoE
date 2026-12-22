#!/usr/bin/env python3
"""Check the claims a support plan makes about this tree.

Two plans are checked: INKLING_2_MINI_SUPPORT_PLAN.md (the Inkling 2 port) and
NEMOCHONK_SUPPORT_PLAN.md (the Mistral 5 Nano port).  The Inkling plan carries
a global slice sequence; the NemoChonk plan is phase-only, so the slice checks
are skipped for a plan that declares no slice headings at all (and the
non-vacuity floor is applied only to the plan that has them).

The plan is 6,000 lines of forward-looking prose that outlives the code it
describes, and four of the checks below each fire on a defect that had already
shipped before anyone noticed:

  1. `-only-testing:` identifiers that name nothing.  The plan printed
     `-only-testing:DynaMoETests/Inkling2LogicTests`, which is a FILE holding
     about thirty XCTestCase classes, so the filter executed zero tests and
     exited 0 with TEST EXECUTE SUCCEEDED.
  2. Swift file paths that do not exist.  Five of the sixteen rows in section
     4.2's new-files table name files that were never created under those
     names (three shipped under other names, two are unbuilt).
  3. `Tools/` scripts that do not exist.
  4. Slice numbering that restarts.  Phase 7's own first two records were
     numbered 1 and 2 beside a global sequence already at 68.

A line may opt out of check 2 with the marker `as built` (the responsibility
moved to another file, which the same line names) or `not built` (the work is
unfinished).  Both are asserted by this tool to be about a file that really is
absent, so the marker cannot be used to silence a typo in a file that exists.

Usage:  python3 Tools/plan_lint.py [--plan PATH] [--root PATH]
Exit 0 = no findings, 1 = findings, 2 = the plan could not be read.
"""

import argparse
import os
import re
import sys


# A declaration may carry attributes AND modifiers, in any order: `@MainActor
# final class X: XCTestCase` and `@MainActor @discardableResult func testX()`
# are both real here, and a pattern that allowed only modifiers reported live
# classes and cases as missing.
_MODIFIER = r"(?:final|public|internal|private|fileprivate|open|nonisolated|override)\s+"
_ATTRIBUTE = r"@\w+(?:\([^)]*\))?\s+"
_MODIFIERS = r"(?:(?:" + _MODIFIER + r")|(?:" + _ATTRIBUTE + r"))*"

_CLASS = re.compile(
    r"^" + _MODIFIERS + r"class\s+(\w+)\s*:\s*XCTestCase"
)
_EXTENSION = re.compile(r"^" + _MODIFIERS + r"extension\s+(\w+)\b")
_METHOD = re.compile(r"^\s+" + _MODIFIERS + r"func\s+(test\w+)\s*\(\s*\)\s*(?:async\s+)?(?:throws\s+)?\{?")


def read_tests(root):
    """Map every XCTestCase class to the test methods in its body.

    A class's cases live in the class body AND in any `extension` of it, so an
    extension of a known test class is treated as part of that class. A
    declaration's body is taken to end at the first `}` in column zero -- see the
    note at that check for why counting braces is worse in these files.
    """
    classes = {}
    directory = os.path.join(root, "DynaMoE", "DynaMoETests")
    sources = []
    for name in sorted(os.listdir(directory)):
        if not name.endswith(".swift"):
            continue
        path = os.path.join(directory, name)
        with open(path, encoding="utf-8") as handle:
            sources.append((name, handle.read().split("\n")))
    # Pass one: every class declaration, from every file. An extension is only
    # attributable to a class that is already known, and the files are read in
    # name order -- so `extension Inkling2VisionTests` in
    # `Inkling2PhaseFiveTests.swift` used to be dropped because
    # `Inkling2VisionTests.swift` sorts after it, and a real case was reported
    # as naming nothing.
    for name, lines in sources:
        for line in lines:
            opened = _CLASS.match(line)
            if opened:
                classes.setdefault(opened.group(1), {"file": name, "cases": set()})
    # Pass two: walk each file's declaration bodies.
    for name, lines in sources:
        current = None
        for line in lines:
            # A declaration's body ends at the first `}` in column zero. Counting
            # braces instead looked tighter and was worse: these files carry
            # control-tag literals with `{` in them, so a counter never returned
            # to zero and every class after the first such literal vanished from
            # the map.
            if line.rstrip() == "}":
                current = None
                continue
            if current is None:
                opened = _CLASS.match(line)
                if opened:
                    current = opened.group(1)
                    continue
                extended = _EXTENSION.match(line)
                if extended and extended.group(1) in classes:
                    current = extended.group(1)
                continue
            case = _METHOD.match(line)
            if case:
                classes[current]["cases"].add(case.group(1))
    return classes


def check_test_identifiers(plan, classes):
    """Every -only-testing:DynaMoETests/<Class>[/<case>] must resolve."""
    findings = []
    seen = []
    # A space after the colon is shell-legal and was not matched, so
    # `-only-testing: DynaMoETests/Foo` (the form a reader gets when they paste a
    # command with the argument separated) named nothing and checked nothing.
    for match in re.finditer(
        r"-only-testing:\s*DynaMoETests/([A-Za-z0-9_]+)(?:/([A-Za-z0-9_]+))?", plan
    ):
        seen.append(match.group(0))
        klass, case = match.group(1), match.group(2)
        if klass not in classes:
            findings.append(
                f"test identifier names no class: {match.group(0)} "
                f"(`{klass}` is not an XCTestCase in DynaMoETests; a file name is not a class name)"
            )
            continue
        if case and case not in classes[klass]["cases"]:
            findings.append(
                f"test identifier names no case: {match.group(0)} "
                f"(`{klass}` in {classes[klass]['file']} has no `{case}`)"
            )
    return findings, seen


def check_paths(plan, root):
    """Every Inkling2*/DeepSeekV41* .swift path must exist, or say why not.

    A path may be written bare (`Inkling2Forward.swift`), qualified
    (`DynaMoE/DynaMoETests/Inkling2QueueWaitTests.swift`) or with a line
    suffix; the suffix is not part of the name, and a qualified path resolves
    from the repository root as written. The suffix is whatever follows the
    extension inside the SAME inline-code span, because a reader writes
    `Inkling2Config.swift:290, 295` and `Inkling2Forward.swift:12 (the loop)`
    as readily as `:290-295` -- and the first cut accepted only `:digits`, so
    those two spellings were not counted AT ALL: a real path named in the plan
    was neither checked nor admitted as missing.
    A line's marker covers the paths on that line that are ABSENT: `as built`
    means the responsibility moved (the line names where), `not built` means
    the work is unfinished.  A marker on a line whose paths all exist is a
    finding of its own, because it then silences nothing and hides a typo.
    """
    findings = []
    prefixes = ["", "DynaMoE/", "DynaMoE/DynaMoE/", "DynaMoE/DynaMoE/Inkling2/",
                "DynaMoE/DynaMoE/DeepSeekV41/", "DynaMoE/DynaMoE/NemoChonk/",
                "DynaMoE/DynaMoETests/"]
    path_pattern = re.compile(
        r"`((?:DynaMoE/)?(?:DynaMoETests/|DynaMoE/)?"
        r"(?:Inkling2|DeepSeekV41|NemoChonk)[A-Za-z0-9_/]*\.swift)[^`]*`"
    )
    checked = 0
    for number, line in enumerate(plan.split("\n"), start=1):
        paths = sorted(set(path_pattern.findall(line)))
        if not paths:
            continue
        checked += len(paths)
        absent = [path for path in paths
                  if not any(os.path.exists(os.path.join(root, prefix + path)) for prefix in prefixes)]
        marked = "as built" in line or "not built" in line
        if marked and not absent:
            findings.append(f"line {number}: marked not/as built, but every path on it exists: {', '.join(paths)}")
        elif absent and not marked:
            for path in absent:
                findings.append(f"line {number}: `{path}` does not exist (mark the line `as built` or `not built`)")
        elif absent and "as built" in line and len(absent) == len(paths):
            # `as built` promises the responsibility MOVED and that the line
            # names where. A line where nothing it names exists keeps that
            # promise vacuously, which is how a typo of a real file is silenced:
            # the misspelt path is merely absent, exactly like an unbuilt one.
            # `not built` makes no such promise and is left alone.
            for path in absent:
                findings.append(
                    f"line {number}: marked `as built`, but no path on it exists -- "
                    f"if `{path}` is a typo the marker is silencing it"
                )
    return findings, checked


def check_tools(plan, root):
    findings = []
    checked = 0
    # Backticks are how the prose names a script; a fenced usage block prints the
    # same path without them, and those were not checked at all. Both spellings are
    # accepted, and the pattern requires a real extension so an inline path in a
    # URL or a directory listing cannot claim a script. The path may carry a
    # SUBDIRECTORY: `Tools/sparkle-bin/...` and any future `Tools/<group>/x.py`
    # were unmatched by the flat form, i.e. unchecked.
    pattern = re.compile(r"\b(Tools/[A-Za-z0-9_./\-]+\.(?:py|sh))")
    for number, line in enumerate(plan.split("\n"), start=1):
        for name in sorted(set(pattern.findall(line))):
            checked += 1
            if not os.path.exists(os.path.join(root, name)):
                findings.append(f"line {number}: `{name}` does not exist")
    return findings, checked


def check_numbering(plan):
    """Two sequences share this document; each must be unambiguous.

    A bare `**Progress: slice N,**` belongs to the document's global sequence,
    which is the `### Slice N:` headings' sequence.  A `Phase N slice M` record
    belongs to that phase's own sequence and must sit inside that phase's
    section, which is what stops the misfiling this check was written for:
    Phase 7's first two records were bare, numbered 1 and 2, and filed under
    Phase 8's heading.
    """
    findings = []
    headings = [int(n) for n in re.findall(r"^### Slice (\d+):", plan, re.M)]
    # A plan that never used the slice sequence (the NemoChonk plan is
    # phase-only) has nothing to check here; the Inkling plan's headings were
    # demoted once and that must still be a finding, so the check is skipped
    # only when the document has no slice heading AND no slice record at all.
    has_slice_record = re.search(r"\*\*(?:Progress|Status): [A-Za-z0-9 ,]*?slice \d+", plan) is not None
    if not headings and not has_slice_record:
        return findings, 0, 0, 0
    if not headings:
        findings.append(
            "no `### Slice N:` headings: the global slice sequence cannot be checked at all"
        )
    demoted = re.findall(r"^#{4,} Slice (\d+):", plan, re.M)
    if demoted:
        findings.append(
            f"slice heading(s) below `###`: {demoted[:8]}"
            f"{'...' if len(demoted) > 8 else ''}. A demoted heading is invisible to the "
            "sequence check, so the records it owns stop being numbered against anything"
        )
    if headings != sorted(headings):
        findings.append(f"`### Slice N:` headings are not ascending: {headings}")
    repeated = sorted({n for n in headings if headings.count(n) > 1})
    if repeated:
        findings.append(f"`### Slice N:` headings repeat a number: {repeated}")

    phase_sections = []
    for match in re.finditer(r"^### Phase (\d+):", plan, re.M):
        phase_sections.append((int(match.group(1)), match.start()))
    phase_sections.append((None, len(plan)))

    def phase_at(offset):
        for index in range(len(phase_sections) - 1):
            number, start = phase_sections[index]
            if start <= offset < phase_sections[index + 1][1]:
                return number
        return None

    # The record's spelling varies: it may sit in a list item, and its number may
    # be terminated by a comma, a period, the closing `**`, or nothing. Requiring
    # a column-zero `**` and a trailing comma meant a duplicate written as
    # `- **Progress: slice 41,**` was invisible to the duplicate and gap scans.
    # The scope may carry the comma `**Progress: Phase 7, slice 3**` uses, and a
    # trailing one is stripped before it is read -- with the old pattern that
    # spelling did not match the record at all, so a phase-local record written
    # that way escaped BOTH the misfiling check and the phase's own 1..N check.
    # `(` is a terminator too: `**Progress: slice 1 (duplicate)**` is a record,
    # and leaving it out made exactly that spelling invisible to the duplicate
    # scan -- the one thing a repeated record is written to show.
    record = re.compile(
        r"^[\s>]*(?:[-*+]\s+|\d+\.\s+)?\*\*(Progress|Status): ([A-Za-z0-9 ,]*?)slice "
        r"(\d+)(?=\s*(?:[,.)(]|\*\*|$))",
        re.M,
    )
    global_numbers, scoped = [], {}
    for match in record.finditer(plan):
        scope = re.sub(r"[,\s]+$", "", match.group(2).strip())
        number = int(match.group(3))
        if not scope:
            global_numbers.append(number)
            continue
        phase = re.match(r"Phase (\d+)$", scope)
        if not phase:
            findings.append(f"slice record has an unreadable scope `{scope}` (expected `Phase N`)")
            continue
        where = phase_at(match.start())
        if where != int(phase.group(1)):
            findings.append(
                f"`{scope} slice {number}` is filed inside Phase {where}, not Phase {phase.group(1)}"
            )
        scoped.setdefault(int(phase.group(1)), []).append(number)

    merged = sorted(headings + global_numbers)
    if not merged:
        findings.append("the plan carries no slice record at all (no heading, no `**Progress:` record)")
    repeated = sorted({n for n in merged if merged.count(n) > 1})
    if repeated:
        findings.append(
            f"a number is used twice in the global sequence ({repeated}): "
            "headings and bare `**Progress: slice N**` records share one sequence"
        )
    if merged:
        gaps = [n for n in range(1, merged[-1] + 1) if n not in merged]
        if gaps:
            findings.append(f"the global sequence has gaps: {gaps[:12]}{'...' if len(gaps) > 12 else ''}")
    for phase, numbers in sorted(scoped.items()):
        if numbers != list(range(1, len(numbers) + 1)):
            findings.append(f"Phase {phase}'s own slice numbers are not 1..N: {numbers}")
    return findings, len(headings), len(global_numbers), sum(len(v) for v in scoped.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plan", default="INKLING_2_MINI_SUPPORT_PLAN.md")
    parser.add_argument("--root", default=".")
    arguments = parser.parse_args()

    plan_path = os.path.join(arguments.root, arguments.plan)
    try:
        with open(plan_path, encoding="utf-8") as handle:
            plan = handle.read()
    except OSError as error:
        print(f"cannot read {plan_path}: {error}", file=sys.stderr)
        return 2

    try:
        classes = read_tests(arguments.root)
    except OSError as error:
        print(f"cannot list the test directory under {arguments.root}: {error}", file=sys.stderr)
        return 2
    findings, identifiers = check_test_identifiers(plan, classes)
    path_findings, paths = check_paths(plan, arguments.root)
    tool_findings, tools = check_tools(plan, arguments.root)
    number_findings, headings, global_records, local_records = check_numbering(plan)
    findings += path_findings + tool_findings + number_findings

    # Non-vacuity: every check above can only find what the plan still
    # MENTIONS, so a plan with a section deleted or reworded reports no findings
    # at all. These floors are far below the current counts (they catch
    # deletion, not pin a number).
    if not identifiers:
        findings.append("no -only-testing identifier found: the verification commands may be gone")
    if paths == 0:
        findings.append("no file path found: the plan may have lost its file references")
    if tools == 0:
        findings.append("no Tools/ script found: the plan may have lost its tooling section")
    # Only a plan that USES the slice sequence can lose it. The NemoChonk plan
    # is phase-only: it has no slice heading and no slice record, and its prose
    # says "the next slice" without ever numbering one.
    if headings == 0 and (global_records > 0 or local_records > 0):
        findings.append("no slice heading found: the plan may have lost its slice records")

    print(
        f"{len(classes)} test classes, {len(identifiers)} -only-testing identifier(s), "
        f"{paths} file path(s), {tools} Tools/ script(s), "
        f"{headings} slice heading(s), {global_records} global record(s), {local_records} phase-local record(s)"
    )
    for finding in findings:
        print("  " + finding)
    print(f"{len(findings)} finding(s)")
    return 0 if not findings else 1


if __name__ == "__main__":
    sys.exit(main())
