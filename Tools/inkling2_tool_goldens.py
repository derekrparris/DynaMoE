#!/usr/bin/env python3
"""Phase 4 prompt goldens for Inkling 2, rendered by the checkpoint's own template.

The cases cover what the text path does not: tool DECLARATIONS, assistant TOOL
CALLS (escaped, nested, repeated, truncated), and named tool RESULTS. Each is
rendered by `transformers`' own `render_jinja_template` against the checkpoint's
`chat_template.jinja`, so the Swift renderer is compared with the template
rather than with a transcription of it -- the same rule the text goldens follow.

Requires the pinned reference environment (jinja2 + transformers). Writes
`/tmp/inkling2_tool_goldens.json` by default; pass a path as argv[1].
"""
import json
import os
import sys

# The snapshot is resolved, not written down: a hardcoded absolute path is a
# tool that only runs on one machine. `INKLING2_SNAPSHOT` overrides it (a
# different revision, or a copy outside the hub cache).
SNAPSHOT = os.environ.get("INKLING2_SNAPSHOT") or os.path.expanduser(
    "~/.cache/huggingface/hub/"
    "models--thinkingmachines--Inkling-2-Mini/snapshots/c9d028302cd0f035fdf8e7e91f089a4ce94d2195"
)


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
            f"{error}. Set INKLING2_SNAPSHOT to a snapshot directory that holds "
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


def main():
    output = sys.argv[1] if len(sys.argv) > 1 else "/tmp/inkling2_tool_goldens.json"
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


if __name__ == "__main__":
    main()
