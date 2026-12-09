#!/usr/bin/env python3
"""Phase 4 prompt goldens for Inkling 2, rendered by the checkpoint's own template.

The cases cover what the text path does not: tool DECLARATIONS, assistant TOOL
CALLS (escaped, nested, repeated, truncated), and named tool RESULTS. Each is
rendered by `transformers`' own `render_jinja_template` against the checkpoint's
`chat_template.jinja`, so the Swift renderer is compared with the template
rather than with a transcription of it -- the same rule the text goldens follow.

Requires the pinned reference environment (jinja2 + transformers). Writes
`/tmp/inkling2_tool_goldens.json` by default; pass another path as `--out`.

The snapshot comes from `Tools/inkling2_snapshot.py`, the one place every Inkling
2 producer answers "which snapshot" (canonical `INKLING_SNAPSHOT`, the deprecated
`INKLING2_SNAPSHOT` still accepted, the pin as the fallback). This tool used to
read only the deprecated spelling, so a shell that exported the canonical one got
that directory everywhere except here.

The output path is an ARGUMENT, so it is resolved rather than handed to `open`
raw: `sys.argv[1]` used to be taken as a filename verbatim, which made `-h` a file
called `./-h`, resolved a relative path against whatever directory the caller
happened to be in, and failed inside `open()` with an `IsADirectoryError` for a
directory instead of naming the argument that was wrong.
"""
import argparse
import json
import os
import sys

from inkling2_snapshot import (
    SNAPSHOT_ENV,
    resolve_file_argument,
    snapshot_from_environment,
)

# The snapshot is resolved, not written down: a hardcoded absolute path is a
# tool that only runs on one machine.
SNAPSHOT = snapshot_from_environment()


def reference_renderer():
    """The checkpoint's own renderer, or a sentence naming what is missing.

    Both the import and the template read are DEFERRED here rather than run at
    module scope. At module scope they raise `ImportError` or `FileNotFoundError`
    while Python is still importing this file, which is a traceback in a place no
    reader looks and no message naming the snapshot -- the shape
    `Tools/inkling2_logits_ref.py` and `inkling2_goldens.py` already refuse their
    own reference halves in.
    """
    try:
        from transformers.utils import chat_template_utils as ctu
    except ImportError as error:
        raise SystemExit(
            f"{error}. This tool renders the checkpoint's OWN template and needs the "
            "pinned reference environment (`jinja2` plus a `transformers` carrying "
            "`render_jinja_template`)."
        )
    path = os.path.join(SNAPSHOT, "chat_template.jinja")
    try:
        with open(path) as handle:
            template = handle.read()
    except OSError as error:
        raise SystemExit(
            f"{error}. Set {SNAPSHOT_ENV} to a snapshot directory that holds "
            "`chat_template.jinja`."
        )
    return ctu, template


# The template's own effort map, so a case can name the effort it renders.
EFFORTS = {"none": 0.0, "minimal": 0.1, "low": 0.2, "medium": 0.7, "high": 0.9,
           "xhigh": 0.99, "max": 0.99}

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file from disk.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}, "limit": {"type": "integer"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "no_args_tool",
            # No description and no parameters: the template must still emit
            # every key with its default.
            "parameters": {},
        },
    },
]

CASES = [
    {
        "name": "declarationOnly",
        "messages": [{"role": "user", "content": "hi"}],
        "tools": TOOLS[:1],
        "effort": "high",
    },
    {
        "name": "declarationDefaults",
        "messages": [{"role": "user", "content": "hi"}],
        "tools": TOOLS,
        "effort": "high",
    },
    {
        "name": "callWithNestedArguments",
        "messages": [
            {"role": "user", "content": "read it"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "function": {
                            "name": "read_file",
                            # Nested object, array, boolean, number, and a string
                            # whose escapes and unicode must survive the round trip.
                            "arguments": {
                                "path": "a \"quoted\"/file.txt",
                                "options": {"limit": 3, "strict": True, "tags": ["x", "y"]},
                                "note": "line\nbreak \u00e9\u4e2d",
                            },
                        },
                    }
                ],
            },
        ],
        "tools": TOOLS[:1],
        "effort": "low",
    },
    {
        "name": "twoCallsInOneTurn",
        "messages": [
            {"role": "user", "content": "read both"},
            {
                "role": "assistant",
                "content": "I'll read both.",
                "tool_calls": [
                    {"id": "call_1", "function": {"name": "read_file", "arguments": {"path": "a.txt"}}},
                    {"id": "call_2", "function": {"name": "read_file", "arguments": {"path": "b.txt"}}},
                ],
            },
        ],
        "tools": TOOLS[:1],
        "effort": "high",
    },
    {
        "name": "callThenNamedResult",
        "messages": [
            {"role": "user", "content": "read it"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": "call_1", "function": {"name": "read_file", "arguments": {"path": "a.txt"}}}
                ],
            },
            # The template writes the tool's NAME straight after the role
            # marker, taken from `name` or resolved from `tool_call_id`.
            {"role": "tool", "tool_call_id": "call_1", "content": "file contents"},
            {"role": "user", "content": "summarize"},
        ],
        "tools": TOOLS[:1],
        "effort": "high",
    },
    {
        "name": "callThenResultByName",
        "messages": [
            {"role": "user", "content": "read it"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": "call_1", "function": {"name": "read_file", "arguments": {}}}
                ],
            },
            {"role": "tool", "name": "read_file", "content": "file contents"},
        ],
        "tools": None,
        "effort": "high",
    },
    {
        # The template writes the role marker inside its PER-PART loop, so a
        # message that arrives as several parts is several markers rather than
        # one. A renderer that emitted the marker once per MESSAGE matched every
        # single-part turn and was off-template on every image-plus-text one.
        "name": "multiPartUserTurn",
        "messages": [
            {"role": "system", "content": "You are terse."},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "before"},
                    {"type": "image", "image_url": {"url": "ignored"}},
                    {"type": "text", "text": "after"},
                ],
            },
        ],
        "tools": None,
        "effort": "high",
    },
    {
        # The same rule for a TOOL result, where each marker also carries the
        # tool's name: a multi-part result repeats the whole header, not just
        # the content type.
        "name": "multiPartToolResult",
        "messages": [
            {"role": "user", "content": "look"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "function": {"name": "read_file", "arguments": {"path": "a.txt"}},
                    }
                ],
            },
            {
                "role": "tool",
                "name": "read_file",
                "content": [
                    {"type": "text", "text": "the file"},
                    {"type": "image", "image_url": {"url": "ignored"}},
                ],
            },
            {"role": "user", "content": "describe"},
        ],
        "tools": None,
        "effort": "low",
    },
    {
        "name": "reasoningThenCall",
        "messages": [
            {"role": "user", "content": "read it"},
            {
                "role": "assistant",
                "reasoning_content": "I should read the file.",
                "content": None,
                "tool_calls": [
                    {"id": "call_1", "function": {"name": "read_file", "arguments": {"path": "a.txt"}}}
                ],
            },
        ],
        "tools": TOOLS[:1],
        "effort": "medium",
    },
    {
        "name": "reasoningAndTextAndCall",
        "messages": [
            {"role": "user", "content": "read it"},
            {
                "role": "assistant",
                "reasoning_content": "Thinking.",
                "content": "Reading now.",
                "tool_calls": [
                    {"id": "call_1", "function": {"name": "read_file", "arguments": {"path": "a.txt"}}}
                ],
            },
        ],
        "tools": None,
        "effort": "high",
    },
]


def parse_arguments(argv):
    """`--out` as a RESOLVED path, which `sys.argv[1]` was not.

    argparse is what makes a flag a flag: the bare `sys.argv[1]` this used to read
    turned `-h` into an output file and left a mistyped option to be created as a
    file name. The path itself is resolved and shape-checked by the shared helper,
    so a directory -- or a parent that does not exist -- is refused by name.
    """
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--out", default="/tmp/inkling2_tool_goldens.json",
        help="where to write the goldens (default: %(default)s)",
    )
    args = parser.parse_args(argv)
    args.out = resolve_file_argument(args.out, "--out")
    return args


def selftest():
    """The argument half, torch-free: no template, no checkpoint, no jinja2.

    This tool's numbers need the pinned environment, but its COMMAND LINE does
    not, and the command line is where its defect was: `sys.argv[1]` was taken as
    a filename verbatim. Every arm below is one of the shapes that used to be
    accepted -- a flag as a path, a directory, a missing parent -- plus the two
    that have to keep working (the default and a relative path).
    """
    default = parse_arguments([])
    assert default.out == "/tmp/inkling2_tool_goldens.json", default.out

    # A relative path resolves against the caller's cwd, which is the only root a
    # command-line path can mean, and the resolved absolute path is what is
    # printed -- so a reader can find the file it just wrote.
    relative = parse_arguments(["--out", "relative_goldens.json"]).out
    assert os.path.isabs(relative), relative
    assert relative == os.path.join(os.getcwd(), "relative_goldens.json"), relative

    # A directory is refused by name rather than by an `IsADirectoryError`.
    try:
        parse_arguments(["--out", os.getcwd()])
    except SystemExit as error:
        assert "--out" in str(error) and "is a directory" in str(error), error
    else:
        raise AssertionError("a directory was accepted as the output path")

    # A parent that does not exist is refused by name, so a typo cannot look like
    # a successful run that wrote somewhere else.
    try:
        parse_arguments(["--out", "/nonexistent/dir/goldens.json"])
    except SystemExit as error:
        assert "does not exist" in str(error), error
    else:
        raise AssertionError("a path with a missing parent was accepted")

    # A flag is a flag: the old code made `-h` a file name. argparse prints usage
    # and exits 0, which is what a reader expects of `-h` and what the old path
    # never did; the two lines it prints are swallowed so this selftest reads as
    # its own output.
    import contextlib
    import io

    try:
        with contextlib.redirect_stdout(io.StringIO()):
            parse_arguments(["-h"])
    except SystemExit as error:
        assert error.code == 0, f"`-h` exited {error.code}: it was taken as a path"
    else:
        raise AssertionError("`-h` was accepted as an output path")

    # The snapshot read is the shared one, so this tool and its siblings cannot
    # disagree about which checkpoint they are measuring.
    assert os.path.isabs(SNAPSHOT) or SNAPSHOT.startswith("~"), SNAPSHOT
    assert os.path.basename(os.path.normpath(SNAPSHOT)) == os.path.basename(SNAPSHOT)

    print(
        "selftest: --out is parsed, resolved against the cwd and refused by name when "
        "it is a directory or has a missing parent; `-h` is a flag and not a file name; "
        f"the snapshot comes from the shared read ({SNAPSHOT_ENV})"
    )
    return 0


def main(argv=None):
    output = parse_arguments(sys.argv[1:] if argv is None else argv).out
    ctu, template = reference_renderer()
    root = {}
    for case in CASES:
        rendered, _ = ctu.render_jinja_template(
            [case["messages"]],
            tools=case["tools"],
            chat_template=template,
            reasoning_effort=EFFORTS[case["effort"]],
        )
        root[case["name"]] = {
            "rendered": rendered[0] if isinstance(rendered, list) else rendered,
            "effort": case["effort"],
            "tools": case["tools"],
        }
    with open(output, "w") as handle:
        json.dump(root, handle, indent=1, ensure_ascii=False)
    print(f"wrote {len(root)} case(s) to {output}")
    return 0


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(selftest())
    sys.exit(main())
