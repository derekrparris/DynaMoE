#!/usr/bin/env python3
"""Run the pinned Inkling 2 reference and dump the logits its Swift gates read.

Three Swift cases and one committed diagnostic read reference dumps whose only
producer was named in their own source and had never been committed:

    prompt   `/tmp/inkling2_tool_logits_ref_fp32.json` (FP32, the yardstick) and
             `/tmp/inkling2_tool_logits_ref.json` (BF16, the shipped dtype),
             plus the full `[positions, vocabulary]` arrays beside them as
             `/tmp/inkling2_tool_logits_full[_fp32].npy`. Read by
             `Inkling2DeviceKernelTests.testTheHostRankingMatchesTheReferencePositionByPosition`
             (which indexes `promptIds` and, per position, `position`, `ids`,
             `logits`) and by `Tools/inkling2_compare_logits.py` (the `.npy`
             pair, as the offline per-position comparison). Its
             `provenance.prompt` is the TEXT it was taken from (`--prompt`,
             `--prompt-file`, or the template's render of the default), so the
             artifact names the conversation its numbers describe; a run whose
             ids were given literally records `null`, because no text produced
             them.

    tail     `/tmp/inkling2_tool_logits_tail[_fp32].json` carrying `promptIds`,
             `continuation` and the continuation positions' `positions` rows,
             plus `/tmp/inkling2_tool_logits_tail_fp32.index.json` (`firstPosition`,
             `rowWidth`, `rowCount`) and the raw little-endian Float32 rows in
             `/tmp/inkling2_tool_logits_tail_fp32.bin`. Read by
             `testWhereTheDeviceContinuationLeavesTheReference`, which needs a
             whole-row cosine and not only the eight ids both sides print.

    greedy   `/tmp/inkling2_greedy_ref.json` carrying `cases`: `prompt` (the raw
             user text), `ids` (the rendered prompt's token ids), `continuation`
             (greedy decoded ids) and `text`. Read by
             `Inkling2LogicTests.testGreedyContinuationsMatchTheReference`, which
             re-renders each `prompt` through `Inkling2Prompt().render(...)` and
             ASSERTS its ids match `ids` -- so a prompt this tool renders
             differently from the app fails loudly as a prompt disagreement and
             never quietly measures a different conversation.

All three were previously `/tmp/*.py` files outside version control, which is
why no fresh machine could reproduce them. This tool is the committed form.

WHAT IT CANNOT DO, stated plainly: the reference environment is not part of this
repository. `transformers` must carry `Inkling2LoopForConditionalGeneration`,
which is not in the public package, and torch must be present. On a machine
without them every subcommand exits with a sentence saying so and pointing at
`--selftest`, which needs neither.

THE PADDING RULE, which no value comparison can see. The checkpoint's
unembedding is `[vocab_size, hidden]` = `[201024, 2304]`, and `hf_quant_config`
pads it, but the PORT emits `unpadded_vocab_size` = 200,058 logits --
`Inkling2Config` reads the field, `Inkling2Forward.rawLogits` asserts the width,
and `Inkling2LogicTests` asserts the gate's dump is 200,058 wide. A reference
dump written straight from `out.logits` is 201,024 wide, so every ranking would
be taken over a vocabulary the port can never produce and the gate would fail on
its first assertion with a number that looks like a conformance problem. Every
row here is therefore trimmed to `unpadded_vocab_size`, and a row SHORTER than
that width is refused rather than padded -- a reference that emits fewer logits
than the port is a configuration disagreement, not something to paper over.

WHY THERE IS NO KV CACHE. `Inkling2LoopForConditionalGeneration` is a research
implementation, and this tool does not know its cache semantics. Every step is
one full forward over the prefix so far with `use_cache=False`: the prompts are
tens of tokens and the continuations are eight, so the quadratic cost is
irrelevant and the arithmetic cannot depend on how a cache is threaded.

THE PROMPT IS THE APP'S, NOT A RE-RENDER, when it matters. The agent case's
prompt carries a system block and tool declarations the APP writes
(`AgentHarness.buildToolsSection`), which the checkpoint template does not
produce identically. That case already has a mode that writes its prompt out
verbatim:

    touch /tmp/dynamoe_inkling2_prompt_only
    # run Inkling2DeviceKernelTests/testATurnAnswersAfterAToolResultOnThePublishedCheckpoint
    # -> /tmp/inkling2_port_prompt.txt and /tmp/inkling2_port_prompt_ids.txt

so `--prompt-file` / `--ids-file` feed those bytes through unchanged. `--prompt`
and `--ids` exist for the cases where a template render is what is being compared
(the greedy subcommand, whose own gate asserts the tokenization agreement).

Requires the pinned reference environment; it downloads nothing, so the snapshot
must already be present. It runs against the PINNED revision and refuses to
substitute another one, because its output is a conformance golden and the
identity check the Swift side performs is not repeated here;
`INKLING_ALLOW_OTHER_SNAPSHOT=1` overrides that with a warning that the dump is
not the validated checkpoint's.

    /tmp/inkling_venv/bin/python Tools/inkling2_logits_ref.py prompt --dtype float32
    /tmp/inkling_venv/bin/python Tools/inkling2_logits_ref.py prompt --dtype bfloat16
    /tmp/inkling_venv/bin/python Tools/inkling2_logits_ref.py prompt \\
        --prompt-file /tmp/inkling2_port_prompt.txt --ids-file /tmp/inkling2_port_prompt_ids.txt
    /tmp/inkling_venv/bin/python Tools/inkling2_logits_ref.py tail --continuation 8
    /tmp/inkling_venv/bin/python Tools/inkling2_logits_ref.py greedy
    /tmp/inkling_venv/bin/python Tools/inkling2_logits_ref.py inventory

The torch-free half is `--selftest`, which drives the SAME emission and contract
code against a fake reference that answers padded rows on purpose, and asserts
that the payloads it writes satisfy the keys the Swift readers actually index --
read out of their own source -- and that a padded row, an unsorted ranking, a
short continuation and a broken case are each rejected. It exists because a
script that can only be exercised on a machine with the reference is a script
nobody has verified, which is exactly how these three came to be missing.

    python3 Tools/inkling2_logits_ref.py --selftest
"""
import argparse
import json
import math
import os
import re
import struct
import sys

from inkling2_snapshot import (
    resolve_snapshot,
    snapshot_from_environment,
    snapshot_name,
)

# WHICH snapshot to run on is one question with one answer, read the same way by
# every producer: `Tools/inkling2_snapshot.py` owns the canonical variable name,
# the deprecated spelling it still accepts, the pinned hub path and the refusal to
# substitute another revision. This block used to carry that logic itself, so a
# shell that exported one of the three spellings set the pin for some tools and
# nothing for the others.
SNAPSHOT = resolve_snapshot(snapshot_from_environment())

# What a dump records as its provenance, which is the DIRECTORY NAME and not the
# path: the Swift reader (`inkling2RequireReferenceSnapshot`) compares it with
# `inkling2SnapshotDirectory().lastPathComponent`, so an absolute path recorded
# here disagreed with a dump produced on this very machine and skipped every gate
# that read it. The name is also the only part that is stable between machines --
# a home directory is not.
SNAPSHOT_NAME = snapshot_name(SNAPSHOT)

PROMPT_JSON = "/tmp/inkling2_tool_logits_ref.json"
PROMPT_FULL = "/tmp/inkling2_tool_logits_full.npy"
TAIL_JSON = "/tmp/inkling2_tool_logits_tail.json"
TAIL_BIN = "/tmp/inkling2_tool_logits_tail.bin"
GREEDY_JSON = "/tmp/inkling2_greedy_ref.json"

def refuse_dtype_overwrite(path, dtype):
    """Refuse to replace a dump whose provenance says another dtype.

    The dump paths are fixed and the Swift gates read them without checking the
    dtype, so a `--dtype bfloat16` run would silently become the float32
    yardstick they compare against.
    """
    try:
        with open(path) as handle:
            existing = json.load(handle)
    except (OSError, ValueError):
        return
    recorded = (existing.get("provenance") or {}).get("dtype")
    if recorded and recorded != dtype:
        raise SystemExit(
            f"{path} holds a {recorded} dump; this run is {dtype}. "
            "Move it aside or pass a different output path."
        )

def holds_other_dtype(path, dtype):
    """Whether `path` is a dump recorded with a DIFFERENT dtype.

    The same rule `inkling2_goldens.py` applies before it clears a canonical
    name: a dump of another dtype is a different run's yardstick, and a refused
    run must not destroy it just because its own output path is free-form.
    """
    try:
        with open(path) as handle:
            existing = json.load(handle)
    except (OSError, ValueError):
        return False
    recorded = (existing.get("provenance") or {}).get("dtype")
    return bool(recorded) and recorded != dtype


DEFAULT_PROMPT = "The capital of France is"
DEFAULT_CONTINUATION = 8
TOP_K = 8

# Separated on purpose: the gate compares DECISIONS, and five prompts that share
# a subject would agree by accident. Short, because the host walk behind the
# other cases is minutes a token.
DEFAULT_CASES = [
    "The capital of France is",
    "Count from one to five, separated by commas:",
    "Write a single line of Python that prints hello.",
    "What is 17 multiplied by 3?",
    "Name the largest planet in the solar system.",
]


# MARK: - Torch-free value plumbing
#
# The payload builders see only these, so the reference run and the self-test
# take the same path. `detach` (torch) and `tolist` (numpy) are accepted so a
# caller can hand a tensor straight in.


def _plain(value):
    """A tensor, array or nesting, as plain Python scalars."""
    # `detach` is asked ONCE: a torch tensor's detached form is still a tensor
    # with a `detach` of its own, so retrying it in a loop recursed forever.
    detach = getattr(value, "detach", None)
    if callable(detach):
        value = detach()
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        value = tolist()
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def as_list(value):
    """One nesting level as a list."""
    if isinstance(value, (list, tuple)):
        return list(value)
    return list(_plain(value))


def top_ranking(logits, count=TOP_K):
    """The `count` highest entries as `(ids, values)`, descending.

    The tiebreak is the LOWER id. The Swift side ranks with
    `indices.sorted { a > b }`, which is an unstable sort, so an exact tie there
    is not deterministic either -- but a dump that reorders between runs makes a
    bisect impossible, so this picks an order and keeps it.
    """
    order = sorted(range(len(logits)), key=lambda index: (-logits[index], index))
    ids = order[:count]
    return ids, [logits[index] for index in ids]


# MARK: - The padding rule
#
# See the module docstring: the checkpoint's unembedding is padded, the port's
# vocabulary is not, and a dump at the padded width ranks over ids the port can
# never emit.


def _config_get(container, name):
    """A config field, from a mapping or an attribute, whichever the object is."""
    if container is None:
        return None
    if isinstance(container, dict):
        return container.get(name)
    return getattr(container, name, None)


def config_holders(config):
    """The text tower first, then the root -- the order `Inkling2Config.decode`
    reads. The checkpoint publishes only the nested form, so this changes
    nothing today; it is here so a config change cannot re-point it silently.
    """
    return (_config_get(config, "text_config"), config)


def config_value(config, name, default=None):
    for holder in config_holders(config):
        value = _config_get(holder, name)
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    return default


def unpadded_width(config):
    """The number of logits the PORT emits, which is what a dump must carry.

    `unpadded_vocab_size` is the field; a config that omits it means the
    unembedding was never padded, so `vocab_size` is the width. Neither present
    is a refusal, because guessing a width would silently rank over a truncated
    vocabulary.
    """
    width = config_value(config, "unpadded_vocab_size")
    if width is None:
        width = config_value(config, "vocab_size")
    if not width:
        raise SystemExit(
            "the config declares neither `unpadded_vocab_size` nor `vocab_size`, so the "
            "logit width is unknown. Pass --width and say which width the port emits."
        )
    return width


def trim_row(row, width):
    """One reference row cut to the port's vocabulary.

    A row WIDER than the port is the padded unembedding and is trimmed. A row
    narrower than the port is refused: the reference then emits fewer logits
    than the graph, so any comparison is against a different model and trimming
    nothing would hide it.
    """
    values = as_list(row)
    if len(values) < width:
        raise SystemExit(
            f"the reference answered {len(values)} logits, but the port emits {width}. "
            "A narrower reference is a configuration disagreement, not something to pad."
        )
    return values[:width]


def trim_rows(rows, width):
    return [trim_row(row, width) for row in rows]


# MARK: - The reference's two interfaces
#
# Everything above emits from these, so the self-test drives the whole path with
# a fake that has neither torch nor the checkpoint.


class Reference:
    """What a run needs from the pinned model.

    `rows(ids)` answers one full-width logit row PER INPUT POSITION, which is
    what a causal forward returns, so a caller never has to know how the model
    exposes its cache -- it does not use one.
    """

    def tokenize(self, text):
        raise NotImplementedError

    def render(self, text, effort):
        raise NotImplementedError

    def rows(self, ids):
        raise NotImplementedError


class TorchReference(Reference):
    """The pinned Transformers implementation.

    Owns the two things that need the checkpoint, and nothing else: a tokenizer,
    the model, and the template renderer. Imports are inside `__init__` so
    importing this module never requires torch.
    """

    def __init__(self, dtype="float32", width=None):
        import torch
        from transformers import AutoConfig, AutoTokenizer, Inkling2LoopForConditionalGeneration
        from transformers.utils import chat_template_utils

        self.torch = torch
        self.chat_template_utils = chat_template_utils
        self.config = AutoConfig.from_pretrained(SNAPSHOT)
        self.tokenizer = AutoTokenizer.from_pretrained(SNAPSHOT)
        self.model = Inkling2LoopForConditionalGeneration.from_pretrained(
            SNAPSHOT,
            dtype={"float32": torch.float32, "bfloat16": torch.bfloat16}[dtype],
            device_map="cpu",
            low_cpu_mem_usage=True,
        )
        self.model.eval()
        self.dtype = dtype
        # The override has to be applied HERE: `unpadded_width` exits when the
        # config declares no width, and it used to do so before the caller's
        # `ref.width = args.width` line ran -- so `--width` could not do the one
        # thing its help names.
        self.width = width if width else unpadded_width(self.config)
        template_path = os.path.join(SNAPSHOT, "chat_template.jinja")
        self.template = open(template_path).read()
        self.eos = config_value(self.config, "eos_token_id")

    def render(self, text, effort):
        """The prompt, by the checkpoint's own template.

        The committed `Tools/inkling2_tool_goldens.py` renders the same way, so
        the app's `Inkling2Prompt` is compared with the template rather than
        with a transcription of it. `add_generation_prompt` is left at its
        default (false) because `Inkling2Prompt.render` writes no assistant
        prefix either; the greedy gate asserts the two tokenizations agree, so a
        difference surfaces there as a prompt disagreement.
        """
        rendered, _ = self.chat_template_utils.render_jinja_template(
            [[{"role": "user", "content": text}]],
            chat_template=self.template,
            reasoning_effort=effort,
        )
        return rendered[0] if isinstance(rendered, list) else rendered

    def tokenize(self, text):
        return [int(token) for token in self.tokenizer(text, add_special_tokens=False)["input_ids"]]

    def decode(self, ids):
        return self.tokenizer.decode(ids)

    def rows(self, ids):
        """One forward, every position's full-width row.

        `use_cache=False` on purpose (see the module docstring), and no
        `torch.no_grad` omission: this is a 19.5 GB model at BF16 and a graph
        retained for a backward pass would not fit.
        """
        with self.torch.no_grad():
            out = self.model(self.torch.tensor([list(ids)]))
        logits = out.logits[0]
        return [as_list(logits[position]) for position in range(len(ids))]


# MARK: - Emission
#
# Each builder returns the payload it would write, so the contract checks and
# the self-test read exactly what lands on disk.


def prompt_payload(ref, ids, source_text=None):
    """`promptIds` plus one `{position, ids, logits}` row per prompt position.

    One forward, not one per position: a causal forward's row at position p is
    the distribution after `ids[:p + 1]` either way, and the difference is
    minutes.

    `source_text` is recorded as `provenance.prompt` and is the TEXT this dump was
    taken from, so the artifact says which conversation its numbers describe. It
    used to be a parameter no caller ever passed, so the field was written as
    `null` on every run -- a provenance key that could never be set, which reads
    as "the text is unknown" when it was in fact known to `main`. A run whose ids
    were given literally (`--ids` / `--ids-file`) records `null` for the honest
    reason: those ids did not come from any text.
    """
    if not ids:
        raise SystemExit("the prompt is empty, so there is no position to dump")
    width = ref.width
    rows = trim_rows(ref.rows(ids), width)
    if len(rows) != len(ids):
        raise SystemExit(
            f"the reference answered {len(rows)} row(s) for {len(ids)} position(s); "
            "a dump with a row per position is what the gate indexes"
        )
    positions = []
    for position, row in enumerate(rows):
        ranked_ids, ranked_values = top_ranking(row)
        positions.append({"position": position, "ids": ranked_ids, "logits": ranked_values})
    return {
        "promptIds": list(ids),
        "positions": positions,
        "vocabulary": width,
        "provenance": {
            "snapshot": SNAPSHOT_NAME,
            "dtype": ref.dtype,
            "prompt": source_text,
            "positionCount": len(ids),
            "rowWidth": width,
            # The full rows, so a reader that wants a cosine over the whole
            # vocabulary does not have to recompute them.
            "fullRows": len(rows),
        },
    }, rows


def tail_payload(ref, ids, count=DEFAULT_CONTINUATION, problems=None):
    """The reference's own greedy continuation, then its row at every one of
    those positions.

    `positions` is keyed at `len(promptIds) + step`, i.e. the position at which
    `continuation[step]` was the INPUT -- so the row is the distribution that
    predicted `continuation[step + 1]`, which is what the reader compares
    (`following`). The final row is therefore a prediction past the end of the
    continuation, which is exactly how an operator sees whether the reference
    would have kept going the same way.

    Returns `(payload, rows)` where `rows` are the continuation positions'
    full-width rows, in step order, for the raw `.bin` beside the JSON.

    `problems`, when given, collects the self-consistency failures described
    below. They are the producer's own admission that a stored row does not
    belong to the continuation it is keyed at, so the caller turns them into a
    CONTRACT problem and the dump is refused: a warning that still wrote the
    canonical name meant a golden the tool had already called wrong was then
    compared against the Swift port, and the mismatch read as a defect of the
    port.
    """
    if not ids:
        raise SystemExit("the prompt is empty, so there is no position to continue from")
    if count < 1:
        raise SystemExit("--continuation must be at least 1")
    if problems is None:
        problems = []
    width = ref.width

    # The predictive row for a prefix, trimmed to the port's vocabulary.
    def next_row(prefix):
        row = trim_row(ref.rows(prefix)[-1], width)
        return row

    continuation = []
    stored = []
    prompt_count = len(ids)

    # Step 0: the prompt's own last row decides continuation[0].
    row = next_row(ids)
    continuation.append(top_ranking(row)[0][0])

    # Steps 1..count-1, and one row PAST the end: feeding continuation[step-1]
    # answers the row at position prompt_count + step - 1, which is what the
    # reader keys. The last iteration therefore stores the row after the final
    # continuation token.
    for step in range(1, count + 1):
        prefix = ids + continuation[:step]
        row = next_row(prefix)
        stored.append(row)
        if step < count:
            continuation.append(top_ranking(row)[0][0])

    # Self-consistency, which is the docstring's "reproduces its own greedy
    # run" -- and it has to be a property that is NOT true by construction.
    # Each stored row is the row at its own absolute position, so ONE forward
    # over the prompt and the whole continuation must contain all of them, and
    # its argmax there must be the next token the chain drew: a row taken from
    # the wrong prefix, or keyed one position off, disagrees with it. Comparing
    # a stored row's argmax with the token that row itself drew (what this
    # check used to do) could never fail.
    full_rows = [trim_row(row, width) for row in ref.rows(ids + continuation[:count])]
    for step, row in enumerate(stored):
        position = prompt_count + step
        if position >= len(full_rows):
            break
        want = full_rows[position]
        got = top_ranking(row)[0][0]
        expected = top_ranking(want)[0][0]
        worst = max(
            (abs(a - b) / max(1.0, abs(a), abs(b)) for a, b in zip(row, want)),
            default=0.0,
        )
        if got != expected or worst > 1e-4:
            problems.append(
                f"the greedy chain disagrees with one full forward at step {step}: "
                f"stored row ranks {got}, the forward ranks {expected}, worst relative "
                f"difference {worst:.2e} -- the row is not the one its position holds"
            )

    positions = []
    for step, row in enumerate(stored):
        ranked_ids, ranked_values = top_ranking(row)
        positions.append({
            "position": prompt_count + step,
            "step": step,
            "ids": ranked_ids,
            "logits": ranked_values,
        })
    payload = {
        "promptIds": list(ids),
        "continuation": continuation,
        "positions": positions,
        "vocabulary": width,
        "provenance": {
            "snapshot": SNAPSHOT_NAME,
            "dtype": ref.dtype,
            "promptCount": prompt_count,
            "continuationCount": len(continuation),
            "firstPosition": prompt_count,
            "rowWidth": width,
        },
    }
    return payload, stored


def greedy_payload(ref, cases, length=DEFAULT_CONTINUATION, effort=0.0):
    """One entry per prompt: the raw text, the rendered prompt's ids, and the
    greedy continuation.

    `prompt` is the RAW text, because the gate re-renders it through
    `Inkling2Prompt().render(turns: [.user([.text(prompt)])], effort: 0)` and
    asserts its own ids equal `ids`. Storing the rendered text instead would
    make that assertion vacuous.
    """
    entries = []
    for text in cases:
        rendered = ref.render(text, effort)
        ids = ref.tokenize(rendered)
        if not ids:
            raise SystemExit(f"the rendered prompt is empty for {text!r}")
        continuation = []
        for _ in range(length):
            row = trim_row(ref.rows(ids + continuation)[-1], ref.width)
            token = top_ranking(row)[0][0]
            continuation.append(token)
            if ref.eos is not None and token == ref.eos:
                break
        entries.append({
            "prompt": text,
            "ids": ids,
            "continuation": continuation,
            "text": ref.decode(continuation) if hasattr(ref, "decode") else "",
            "effort": effort,
        })
    return {
        "cases": entries,
        "provenance": {
            "snapshot": SNAPSHOT_NAME,
            "dtype": ref.dtype,
            "effort": effort,
            "maxTokens": length,
        },
    }


# MARK: - The raw sidecars
#
# The tail reader wants a whole-row cosine, and 130 rows of JSON is 130 floats a
# position it would have to parse. `.npy` for the prompt dump (numpy's own
# container, what `inkling2_compare_logits.py` loads) and an index-plus-raw pair
# for the tail (what the reader looks for by name).


def write_npy_f32(path, rows, width):
    """A v1.0 `.npy` of little-endian Float32, written without numpy.

    Written by hand so this module imports on a machine with neither numpy nor
    torch -- the self-test parses the header back and, when numpy happens to be
    installed, `np.load`s the file to prove the container is real.
    """
    header = (
        "{'descr': '<f4', 'fortran_order': False, 'shape': (%d, %d), }"
        % (len(rows), width)
    )
    prefix = 10  # magic(6) + version(2) + header length(2)
    padding = 64 - (prefix + len(header) + 1) % 64
    padded = header + " " * (padding % 64) + "\n"
    with open(path, "wb") as handle:
        handle.write(b"\x93NUMPY")
        handle.write(struct.pack("<BB", 1, 0))
        handle.write(struct.pack("<H", len(padded)))
        handle.write(padded.encode("latin1"))
        for row in rows:
            if len(row) != width:
                raise SystemExit(
                    f"a row is {len(row)} wide against a declared {width}: the header "
                    "would describe a different shape than the data"
                )
            handle.write(struct.pack("<%df" % width, *row))


def read_npy_header(path):
    """`(rows, width)` from a v1.0 `.npy` header, for the self-test."""
    with open(path, "rb") as handle:
        magic = handle.read(6)
        if magic != b"\x93NUMPY":
            raise SystemExit(f"{path} is not a .npy: magic {magic!r}")
        major, _minor = struct.unpack("<BB", handle.read(2))
        if major != 1:
            raise SystemExit(f"{path} is .npy v{major}, this reader only knows v1.0")
        (length,) = struct.unpack("<H", handle.read(2))
        header = handle.read(length).decode("latin1")
    shape = header[header.index("'shape'"):]
    inside = shape[shape.index("(") + 1:shape.index(")")]
    rows, width = (int(part.strip()) for part in inside.split(","))
    return rows, width


def write_rows(path_json, path_bin, payload, rows, width):
    """The tail's index-plus-raw pair, whose three keys are read by name."""
    index = {
        "firstPosition": payload["provenance"]["firstPosition"],
        "rowWidth": width,
        "rowCount": len(rows),
        "source": path_json,
    }
    stem = path_bin[: -len(".bin")] if path_bin.endswith(".bin") else path_bin
    with open(stem + ".index.json", "w") as handle:
        json.dump(index, handle)
    with open(path_bin, "wb") as handle:
        for row in rows:
            handle.write(struct.pack("<%df" % width, *row))
    return stem + ".index.json", path_bin


def suffixed(path, dtype):
    """`.../x.json` -> `.../x_fp32.json` for the FP32 run.

    The readers probe `_fp32` FIRST and fall back to the unsuffixed name, and
    the plan's rule is that FP32 is the yardstick (the BF16 reference disagrees
    with its own FP32 run by 0.28 mean / 3.7 max and flips argmaxes), so the two
    runs write different names instead of overwriting each other.
    """
    if dtype != "float32":
        return path
    stem, extension = os.path.splitext(path)
    return stem + "_fp32" + extension


def refused_name(path):
    """`.../x.json` -> `.../x.refused.json`: where a refused run writes instead.

    A CONTRACT problem means the dump will not satisfy its gate, and a dump left
    under the gate's own name is worse than none: the gate then reports a numeric
    mismatch that names the arithmetic when the producer itself called the dump
    non-conforming. This is `inkling2_goldens.py`'s rule, which writes `.refused`
    names and clears the canonical ones; the two producers answer the same way so
    a reader cannot tell which one made the file.
    """
    stem, extension = os.path.splitext(path)
    return stem + ".refused" + extension


def remove_quietly(path):
    """Unlink `path` if it exists; a missing file is the desired state."""
    try:
        os.remove(path)
    except OSError:
        pass


# MARK: - Contract checks
#
# Each is a transcription of one reader's requirements, run before the file is
# written AND by the self-test, so a dump that cannot satisfy its gate is caught
# where it is produced rather than on the machine that has the reference. The
# key sets are cross-checked against the Swift source by `reader_keys`.


def _int_list(value, label, problems, non_empty=True):
    if not isinstance(value, list) or (non_empty and not value):
        problems.append(f"{label} must be a {'non-empty ' if non_empty else ''}list")
        return False
    if not all(isinstance(item, int) and not isinstance(item, bool) for item in value):
        problems.append(f"{label} must hold ints")
        return False
    return True


def provenance_problems(payload, problems):
    """The dump's own identity, which every gate reads before a number.

    `inkling2RequireReferenceSnapshot` compares `provenance.snapshot` with a
    directory's LAST PATH COMPONENT, so a dump that records the absolute path is
    refused by the gate that reads it -- on every machine, including the one that
    produced it, which is exactly how three `verifiedAgainstLocalDump` gates sat
    unverified while every check below still passed. A value carrying a separator
    is a defect of the producer, not of the reader.
    """
    provenance = payload.get("provenance")
    if not isinstance(provenance, dict):
        problems.append(
            "provenance must be an object: the gate refuses a dump that does not say which "
            "checkpoint produced its numbers"
        )
        return
    recorded = provenance.get("snapshot")
    if not isinstance(recorded, str) or not recorded:
        problems.append("provenance.snapshot is missing; the gate has nothing to compare")
        return
    if recorded != SNAPSHOT_NAME or "/" in recorded:
        problems.append(
            f"provenance.snapshot is {recorded!r}; the gate compares the directory NAME "
            f"({SNAPSHOT_NAME!r}) and skips a dump recorded against something else"
        )


def _ranking_problems(entry, label, width, problems):
    """One `{position, ids, logits}` row: ints, unique, descending, in range."""
    if not isinstance(entry, dict):
        problems.append(f"{label} is not an object")
        return
    for key in ("position", "ids", "logits"):
        if key not in entry:
            problems.append(f"{label} has no {key}")
            return
    if not isinstance(entry["position"], int):
        problems.append(f"{label} position is not an int")
    ids_ok = _int_list(entry["ids"], f"{label} ids", problems)
    values = entry["logits"]
    if not isinstance(values, list) or not values:
        problems.append(f"{label} logits must be a non-empty list")
        return
    if not all(isinstance(value, (int, float)) and not isinstance(value, bool)
               for value in values):
        problems.append(f"{label} logits must be numbers")
    elif not all(math.isfinite(value) for value in values):
        # A NaN is a float and compares False with everything, so it passes the
        # type check above, sorts arbitrarily and is written as the literal
        # `NaN` -- which the Swift reader cannot parse and turns into a SKIP,
        # i.e. "not run" instead of "wrong".
        problems.append(f"{label} logits carry a non-finite value")
    if ids_ok and len(entry["ids"]) != len(values):
        problems.append(f"{label} carries {len(entry['ids'])} id(s) and {len(values)} logit(s)")
        return
    if ids_ok:
        if len(set(entry["ids"])) != len(entry["ids"]):
            problems.append(f"{label} repeats an id")
        if any(index < 0 or index >= width for index in entry["ids"]):
            problems.append(f"{label} ranks an id outside the {width}-wide vocabulary")
        # Descending is what the reader relies on: it takes `prefix(4)` as a set
        # and `.first` as the argmax, so an unsorted row silently asserts
        # against the wrong ids.
        if any(values[index] < values[index + 1] for index in range(len(values) - 1)):
            problems.append(f"{label} logits are not descending")


def prompt_problems(payload, width, positions=None):
    problems = []
    provenance_problems(payload, problems)
    if not _int_list(payload.get("promptIds"), "promptIds", problems):
        return problems
    ids = payload["promptIds"]
    if positions is None:
        positions = len(ids)
    entries = payload.get("positions")
    if not isinstance(entries, list):
        problems.append("positions must be a list")
        return problems
    if len(entries) != positions:
        problems.append(f"positions holds {len(entries)} row(s), the prompt has {positions}")
    for index, entry in enumerate(entries):
        _ranking_problems(entry, f"position {index}", width, problems)
        if index < len(entries) and isinstance(entry, dict) and entry.get("position") != index:
            problems.append(
                f"positions[{index}] is keyed {entry.get('position')}, the reader matches "
                f"by position and would skip it"
            )
    if payload.get("vocabulary") != width:
        problems.append(
            f"vocabulary is {payload.get('vocabulary')!r}, the port emits {width}: a padded "
            "row ranks over ids the port can never produce"
        )
    return problems


def tail_problems(payload, width, count=None):
    problems = []
    provenance_problems(payload, problems)
    if not _int_list(payload.get("promptIds"), "promptIds", problems):
        return problems
    if not _int_list(payload.get("continuation"), "continuation", problems):
        return problems
    prompt_count = len(payload["promptIds"])
    continuation = payload["continuation"]
    if count is not None and len(continuation) != count:
        problems.append(f"continuation is {len(continuation)} long, {count} was asked for")
    entries = payload.get("positions")
    if not isinstance(entries, list):
        problems.append("positions must be a list")
        return problems
    # One row per continuation position: the reader keys them at
    # `promptCount + step`, and a gap leaves that step with "no reference row".
    if len(entries) != len(continuation):
        problems.append(
            f"positions holds {len(entries)} row(s), the continuation has "
            f"{len(continuation)} position(s)"
        )
    for step, entry in enumerate(entries):
        _ranking_problems(entry, f"step {step}", width, problems)
        if not isinstance(entry, dict):
            continue
        expected = prompt_count + step
        if entry.get("position") != expected:
            problems.append(
                f"positions[{step}] is keyed {entry.get('position')}, the reader looks for "
                f"{expected}"
            )
    if payload.get("vocabulary") != width:
        problems.append(f"vocabulary is {payload.get('vocabulary')!r}, the port emits {width}")
    return problems


def greedy_problems(payload, length=None):
    problems = []
    provenance_problems(payload, problems)
    cases = payload.get("cases")
    if not isinstance(cases, list) or not cases:
        problems.append("cases must be a non-empty list")
        return problems
    for index, entry in enumerate(cases):
        label = f"case {index}"
        if not isinstance(entry, dict):
            problems.append(f"{label} is not an object")
            continue
        if not isinstance(entry.get("prompt"), str) or not entry["prompt"]:
            problems.append(f"{label} has no prompt text")
        _int_list(entry.get("ids"), f"{label} ids", problems)
        if _int_list(entry.get("continuation"), f"{label} continuation", problems):
            if length is not None and len(entry["continuation"]) > length:
                problems.append(
                    f"{label} continuation is longer than the {length} asked for"
                )
        # `text` is read as `entry["text"] as? String ?? ""`, so an absent one is
        # tolerated; a non-string is not.
        if "text" in entry and not isinstance(entry["text"], str):
            problems.append(f"{label} text is not a string")
    return problems


# MARK: - The readers' own keys
#
# The contracts above are transcriptions, and a transcription drifts. These read
# the key sets out of the sources that index them, so the pair is self-checking
# in the only direction that matters: if a reader starts indexing a key this
# tool does not emit -- or stops indexing one it does -- the self-test says so
# here instead of the gate failing later on a machine that has the reference.


READERS = {
    "ranking": (
        "DynaMoE/DynaMoETests/Inkling2DeviceKernelTests.swift",
        "func testTheHostRankingMatchesTheReferencePositionByPosition",
        {"root", "entry"},
    ),
    "tail": (
        "DynaMoE/DynaMoETests/Inkling2DeviceKernelTests.swift",
        "func testWhereTheDeviceContinuationLeavesTheReference",
        {"tailRoot", "index", "entry"},
    ),
    "greedy": (
        "DynaMoE/DynaMoETests/Inkling2LogicTests.swift",
        "func testGreedyContinuationsMatchTheReference",
        {"root", "entry"},
    ),
}

# What each payload is allowed to carry: the keys a reader indexes PLUS the
# provenance this tool adds on purpose. A reader that indexes something outside
# these sets is a drift the self-test reports.
PROMPT_KEYS = {"promptIds", "positions", "vocabulary", "provenance"}
PROMPT_ENTRY_KEYS = {"position", "ids", "logits", "step"}
TAIL_KEYS = {"promptIds", "continuation", "positions", "vocabulary", "provenance"}
TAIL_INDEX_KEYS = {"firstPosition", "rowWidth", "rowCount", "source"}
GREEDY_KEYS = {"cases", "provenance"}
GREEDY_ENTRY_KEYS = {"prompt", "ids", "continuation", "text", "effort"}


def reader_body(path, marker):
    """The source of one function, from `marker` to the next declaration."""
    root = os.path.dirname(os.path.abspath(__file__))
    while True:
        candidate = os.path.join(root, path)
        if os.path.exists(candidate):
            break
        parent = os.path.dirname(root)
        if parent == root:
            raise LookupError(f"no {path} above {__file__}")
        root = parent
    text = open(candidate).read()
    start = text.find(marker)
    if start < 0:
        raise LookupError(f"{path} has no `{marker}`")
    body = text[start:]
    for pattern in (r"\n    func ", r"\n    private func ", r"\n    /// MARK", r"\n}"):
        match = re.search(pattern, body[1:])
        if match:
            body = body[: match.start() + 1]
            break
    return body


def indexed_keys(body, variables):
    """Every `variable["key"]` in one function body, per variable."""
    found = {}
    for variable in variables:
        keys = set(re.findall(rf'\b{re.escape(variable)}\["([A-Za-z_]+)"\]', body))
        if keys:
            found[variable] = keys
    return found


def reader_keys():
    """`{read: {variable: keys}}` for every consumer this tool feeds."""
    return {
        name: indexed_keys(reader_body(path, marker), variables)
        for name, (path, marker, variables) in READERS.items()
    }


def compare_logits_keys():
    """The `.npy` pair `Tools/inkling2_compare_logits.py` loads."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "inkling2_compare_logits.py")
    text = open(path).read()
    return set(re.findall(r'"(/tmp/inkling2_tool_logits_full[A-Za-z0-9_]*\.npy)"', text))


# MARK: - Self-test
#
# A fake reference that answers PADDED rows, so trimming, ranking, emission and
# every contract check run on any machine. It is not a model: the logits are a
# closed-form function of the position, which is enough to prove the widths, the
# key names, the position arithmetic and the refusal paths.


class FakeReference(Reference):
    """Deterministic logits over a vocabulary WIDER than the port's.

    `vocabulary` is the padded unembedding, `width` is what the port emits; every
    row it returns is `vocabulary` wide, so anything that forgets to trim lands
    17 logits of padding in the dump and the checks catch it.
    """

    dtype = "float32"

    def __init__(self, vocabulary=41, width=24, eos=7):
        self.vocabulary = vocabulary
        self.width = width
        self.eos = eos
        self.forwards = 0

    def render(self, text, effort):
        # The template's shape without the template: an effort line, the user
        # turn, and nothing that pretends to be a tokenizer.
        return f"<effort {effort}><user>{text}"

    def tokenize(self, text):
        return [1 + (ord(character) % 23) for character in text] or [1]

    def decode(self, ids):
        return "".join(chr(97 + (token % 26)) for token in ids)

    def rows(self, ids):
        self.forwards += 1
        rows = []
        for position, token in enumerate(ids):
            row = []
            for index in range(self.vocabulary):
                # An argmax that walks with the position, so a row is not a tie
                # and `top_ranking`'s tiebreak is not what asserts the order.
                peak = (position * 3 + 5) % self.width
                row.append(-abs(index - peak) + 0.001 * (index % 7) + 0.0001 * token)
            rows.append(row)
        return rows


def _bump(values, index, amount=100.0):
    """A copy of `values` with one entry raised: a ranking that must be rejected."""
    copy = list(values)
    copy[index] += amount
    return copy


class InconsistentReference(FakeReference):
    """`FakeReference` whose row at one prefix disagrees with its full forward.

    That is exactly the defect the one-forward check exists to catch -- a stored
    row taken from the wrong prefix, or keyed one position off -- and it can only
    be provoked by a reference whose own forwards do not agree with each other.
    The bumped length is a CHAIN call that the full forward does not make, so the
    disagreement is inside the dump rather than in both arms at once.
    """

    def rows(self, ids):
        rows = super().rows(ids)
        if len(ids) == 6:
            rows[-1] = _bump(rows[-1], 0)
        return rows


def selftest():
    ref = FakeReference(vocabulary=41, width=24)
    ids = [3, 9, 14, 2, 7]

    # The width rule, first: a row is trimmed to the port's vocabulary and a
    # narrower reference is refused. This is the defect that would otherwise
    # show up as a conformance failure on the one machine that can run it.
    raw = ref.rows(ids)
    assert len(raw[0]) == 41, f"the fake answered {len(raw[0])} logits, not the padded 41"
    trimmed = trim_row(raw[0], 24)
    assert len(trimmed) == 24, f"trimmed to {len(trimmed)}, not the port's 24"
    assert any(abs(value) > 0.5 for value in raw[0][24:]), (
        "the padding the fake produces carries no signal, so forgetting to trim "
        "would not change a ranking and this test would prove nothing"
    )
    try:
        trim_row([0.0] * 10, 24)
    except SystemExit as error:
        assert "narrower reference" in str(error), error
    else:
        raise AssertionError("a row narrower than the port was accepted")

    # The ranking: descending, deterministic on a tie, and stable.
    ranked, values = top_ranking(trimmed)
    assert len(ranked) == TOP_K, f"ranked {len(ranked)} ids, not {TOP_K}"
    assert all(values[index] >= values[index + 1] for index in range(len(values) - 1))
    tie = [0.0] * 8
    tie[2] = tie[5] = 9.0
    tie_ids, _ = top_ranking(tie, 2)
    assert tie_ids == [2, 5], f"a tie ranked {tie_ids}, not the lower id first"
    assert top_ranking(trimmed) == (ranked, values), "the ranking is not repeatable"

    # The prompt dump.
    prompt, rows = prompt_payload(ref, ids, source_text="a prompt")
    assert len(rows) == len(ids) == len(prompt["positions"])
    assert all(len(row) == 24 for row in rows), "a stored row was not trimmed"
    assert not prompt_problems(prompt, 24), "; ".join(prompt_problems(prompt, 24))
    assert [entry["position"] for entry in prompt["positions"]] == list(range(len(ids)))
    # `provenance.prompt` records the text the dump was taken from. It used to be a
    # parameter no caller passed, so every dump wrote `null` there and the field
    # could never be set; a literal-ids run still records null, because those ids
    # came from no text.
    assert prompt["provenance"]["prompt"] == "a prompt", prompt["provenance"]
    assert prompt_payload(ref, ids)[0]["provenance"]["prompt"] is None, (
        "a dump with no source text invented one"
    )

    # The tail dump, and its sidecar.
    tail_consistency = []
    tail, tail_rows = tail_payload(ref, ids, count=4, problems=tail_consistency)
    assert not tail_consistency, "; ".join(tail_consistency)

    # And the check can FAIL: a reference whose prefixes disagree with its own
    # full forwards must hand back a problem, because that problem is what turns
    # the dump into a refused one. A print-only warning kept the canonical name,
    # so a golden the tool already knew was inconsistent was compared against the
    # Swift port and the mismatch was read as a defect of the port.
    disagreement = []
    tail_payload(InconsistentReference(vocabulary=41, width=24), ids, count=4,
                 problems=disagreement)
    assert disagreement, "an inconsistent reference produced no problem"
    assert any("one full forward" in problem for problem in disagreement), disagreement
    assert len(tail["continuation"]) == 4, tail["continuation"]
    assert len(tail["positions"]) == 4, (
        f"{len(tail['positions'])} position row(s) for a 4-long continuation"
    )
    assert [entry["position"] for entry in tail["positions"]] == [
        len(ids) + step for step in range(4)
    ], "the continuation positions are not keyed at promptCount + step"
    assert not tail_problems(tail, 24, count=4), "; ".join(tail_problems(tail, 24, count=4))
    # The chain is its own greedy run, checked against ONE forward over the
    # whole prompt and continuation: a stored row compared with the token it
    # itself drew could never fail.
    full_rows = [trim_row(row, 24) for row in ref.rows(ids + tail["continuation"])]
    for step, row in enumerate(tail_rows):
        position = len(ids) + step
        assert full_rows[position] == row, (
            f"step {step} stored row {position}, which the full forward does not contain"
        )
        if step + 1 < len(tail["continuation"]):
            assert top_ranking(full_rows[position])[0][0] == tail["continuation"][step + 1], (
                f"step {step} of the full forward does not reproduce the chain"
            )

    # The .npy container, parsed back without numpy, and with numpy when it is
    # there -- which is the only way to know the header is a real one.
    npy_path = "/tmp/inkling2_selftest_rows.npy"
    write_npy_f32(npy_path, rows, 24)
    assert read_npy_header(npy_path) == (len(ids), 24), read_npy_header(npy_path)
    assert os.path.getsize(npy_path) == 128 + len(ids) * 24 * 4, (
        f"{os.path.getsize(npy_path)} bytes for {len(ids)} rows of 24"
    )
    try:
        import numpy
    except ImportError:
        print("selftest: numpy is absent, so the .npy round trip is header-only")
    else:
        loaded = numpy.load(npy_path)
        assert loaded.shape == (len(ids), 24), loaded.shape
        assert abs(float(loaded[0][0]) - rows[0][0]) < 1e-6, (
            f"numpy read {float(loaded[0][0])}, the writer put {rows[0][0]}"
        )
        print(f"selftest: numpy read the .npy back as {loaded.shape}")

    # The tail's index+raw pair, whose three keys the reader reads by name.
    tail_json = "/tmp/inkling2_selftest_tail.json"
    tail_bin = "/tmp/inkling2_selftest_tail.bin"
    index_path, bin_path = write_rows(tail_json, tail_bin, tail, tail_rows, 24)
    index = json.load(open(index_path))
    assert index["firstPosition"] == len(ids), index
    assert index["rowWidth"] == 24 and index["rowCount"] == 4, index
    assert os.path.getsize(bin_path) == 4 * 24 * 4, os.path.getsize(bin_path)

    # The greedy dump.
    greedy = greedy_payload(ref, ["hi", "there"], length=3)
    assert len(greedy["cases"]) == 2, greedy
    assert not greedy_problems(greedy, length=3), "; ".join(greedy_problems(greedy, 3))
    assert greedy["cases"][0]["prompt"] == "hi", (
        "the case stored something other than the raw prompt text"
    )
    # A greedy case stops at EOS instead of filling the budget. The EOS is the
    # token the fake's FIRST forward peaks at, taken from a run rather than
    # guessed: with a guessed EOS the fake never emits, the loop simply runs to
    # its bound and `<= length` is true of any answer at all, so the old version
    # of this line could not fail.
    first = greedy_payload(FakeReference(vocabulary=41, width=24), ["hi"], length=1)
    first_token = first["cases"][0]["continuation"][0]
    stopped = greedy_payload(
        FakeReference(vocabulary=41, width=24, eos=first_token), ["hi"], length=5
    )
    assert len(stopped["cases"][0]["continuation"]) == 1, (
        f"an EOS at the first draw produced {len(stopped['cases'][0]['continuation'])} "
        f"tokens: {stopped['cases'][0]['continuation']}"
    )

    # The provenance every gate reads first. It is the directory NAME, not the
    # path: recording the absolute path made all four consumers skip on every
    # machine, including the one that wrote the dump, and nothing here checked
    # it. All three payloads carry it, so all three are asked.
    #
    # `provenance_problems` COLLECTS into the list it is given and returns None,
    # so `assert not provenance_problems(payload, [])` could never fail. The
    # list is the answer.
    for label, payload in (("prompt", prompt), ("tail", tail), ("greedy", greedy)):
        problems = []
        provenance_problems(payload, problems)
        assert not problems, (
            f"the {label} dump's provenance would be refused by its gate: "
            + "; ".join(problems)
        )

    # Every check must reject the defect it exists for: a checker that accepts
    # these is testing nothing.
    broken = []

    # The provenance defect, in the shape it was actually shipped: the absolute
    # path the producers recorded until it was found.
    absolute = {**prompt, "provenance": {**prompt["provenance"], "snapshot": SNAPSHOT}}
    broken.append(("a dump recording the snapshot PATH", prompt_problems(absolute, 24)))
    missing = {**prompt, "provenance": {}}
    broken.append(("a dump with no recorded snapshot", prompt_problems(missing, 24)))

    # The padded width: the payload says 41, the plate says 24. This is the one
    # defect whose only other symptom is a gate failing on a number that reads
    # like a conformance problem.
    padded = {**prompt, "vocabulary": ref.vocabulary}
    broken.append(("a dump at the padded width", prompt_problems(padded, ref.width)))

    ragged = {
        **prompt,
        "positions": [
            {**entry, "ids": entry["ids"] + [entry["ids"][0]]}
            for entry in prompt["positions"]
        ],
    }
    broken.append(("a row with more ids than logits", prompt_problems(ragged, ref.width)))

    miskeyed = {**prompt, "positions": [{**prompt["positions"][0], "position": 99}]
                + prompt["positions"][1:]}
    broken.append(("a row keyed at the wrong position", prompt_problems(miskeyed, 24)))

    unsorted_row = dict(prompt["positions"][0])
    unsorted_row["logits"] = _bump(unsorted_row["logits"], len(unsorted_row["logits"]) - 1, 1e6)
    broken.append((
        "an unsorted ranking",
        prompt_problems({**prompt, "positions": [unsorted_row] + prompt["positions"][1:]}, 24),
    ))

    out_of_range = dict(prompt["positions"][0], ids=[24] * len(prompt["positions"][0]["ids"]))
    broken.append((
        "an id outside the vocabulary",
        prompt_problems({**prompt, "positions": [out_of_range] + prompt["positions"][1:]}, 24),
    ))

    broken.append(("a short tail", tail_problems({**tail, "positions": tail["positions"][:-1]}, 24)))
    broken.append((
        "a tail keyed one position early",
        tail_problems(
            {**tail, "positions": [{**tail["positions"][0], "position": len(ids) - 1}]
             + tail["positions"][1:]},
            24,
        ),
    ))
    broken.append(("a tail with no continuation", tail_problems({**tail, "continuation": []}, 24)))
    broken.append((
        "a greedy case with no prompt",
        greedy_problems({"cases": [{**greedy["cases"][0], "prompt": ""}]}),
    ))
    broken.append((
        "a greedy case with a non-int id",
        greedy_problems({"cases": [{**greedy["cases"][0], "ids": ["1", "2"]}]}),
    ))
    broken.append(("no cases at all", greedy_problems({"cases": []})))
    nan_row = dict(prompt["positions"][0])
    nan_row["logits"] = [float("nan")] + nan_row["logits"][1:]
    broken.append((
        "a row with a non-finite logit",
        prompt_problems({**prompt, "positions": [nan_row] + prompt["positions"][1:]}, 24),
    ))

    for label, problems in broken:
        assert problems, f"the contract check accepted a broken dump: {label}"

    # The other direction of the key contract: every payload carries only what
    # its constants document -- the keys a reader indexes plus the provenance
    # this tool adds on purpose -- so a new field is a decision, not a drift.
    assert set(prompt) <= PROMPT_KEYS, set(prompt) - PROMPT_KEYS
    assert all(set(entry) <= PROMPT_ENTRY_KEYS for entry in prompt["positions"]), (
        set().union(*(set(entry) for entry in prompt["positions"])) - PROMPT_ENTRY_KEYS
    )
    assert set(tail) <= TAIL_KEYS, set(tail) - TAIL_KEYS
    assert set(index) <= TAIL_INDEX_KEYS, set(index) - TAIL_INDEX_KEYS
    assert set(greedy) <= GREEDY_KEYS, set(greedy) - GREEDY_KEYS
    assert all(set(entry) <= GREEDY_ENTRY_KEYS for entry in greedy["cases"]), (
        set().union(*(set(entry) for entry in greedy["cases"])) - GREEDY_ENTRY_KEYS
    )

    print(
        f"selftest: prompt {len(prompt['positions'])} position(s), tail "
        f"{len(tail['positions'])} position(s) for a {len(tail['continuation'])}-long "
        f"continuation, {len(greedy['cases'])} greedy case(s), all "
        f"{ref.width}-wide from a {ref.vocabulary}-wide reference"
    )
    print(f"selftest: {ref.forwards} forward(s) against the fake reference")

    # The readers' own keys, in both directions.
    try:
        keys = reader_keys()
        npy_paths = compare_logits_keys()
    except (LookupError, OSError) as error:
        print(f"selftest: skipped the reader cross-check ({error})")
    else:
        expectations = [
            ("promptIds", keys["ranking"]["root"], {"promptIds", "positions"}),
            ("position ids/logits", keys["ranking"]["entry"], {"position", "ids", "logits"}),
            ("tail root", keys["tail"]["tailRoot"], {"promptIds", "continuation", "positions"}),
            ("tail index", keys["tail"]["index"], {"firstPosition", "rowWidth", "rowCount"}),
            ("greedy root", keys["greedy"]["root"], {"cases"}),
            ("greedy case", keys["greedy"]["entry"],
             {"prompt", "ids", "continuation", "text"}),
        ]
        for label, found, emitted in expectations:
            if not found:
                print(f"selftest: WARNING the {label} reader's keys could not be parsed")
                continue
            missing = found - emitted
            assert not missing, (
                f"the {label} reader indexes {sorted(missing)}, which this tool does not emit"
            )
        assert npy_paths, (
            "Tools/inkling2_compare_logits.py names no .npy dump, so the prompt subcommand's "
            "sidecar no longer has a consumer"
        )
        expected_npy = {PROMPT_FULL, suffixed(PROMPT_FULL, "float32")}
        assert npy_paths == expected_npy, (
            f"the comparison reads {sorted(npy_paths)}, this tool writes {sorted(expected_npy)}"
        )
        print(
            "selftest: the reader cross-check agrees on "
            f"{sorted(keys['ranking']['root'] | keys['ranking']['entry'])} (ranking), "
            f"{sorted(keys['tail']['tailRoot'] | keys['tail']['index'])} (tail), "
            f"{sorted(keys['greedy']['root'] | keys['greedy']['entry'])} (greedy), and "
            f"{sorted(npy_paths)} (the .npy pair)"
        )

    for path in (npy_path, tail_json, tail_bin, index_path):
        try:
            os.remove(path)
        except OSError:
            pass

    # The EXIT CODE is part of the contract. A run that admits its own dump will
    # not satisfy its gate must not report success -- it did exactly that until
    # the eighth review, and every caller (a shell `&&` chain included) read it as
    # a clean run and then measured against the dump. The WRITE PATH is the other
    # half: a refused run must not leave the gate's own name behind, so the name
    # it writes is asserted too (`inkling2_goldens.py`'s rule).
    assert report([], "/dev/null") == 0
    assert report(["selftest: a deliberately broken payload"], "/dev/null") == 1
    assert report(
        ["selftest: a deliberately broken payload"], "/dev/null", diagnostics_only=True
    ) == 0
    assert refused_name("/tmp/x.logits_fp32.json") == "/tmp/x.logits_fp32.refused.json", (
        "a refused dump must not keep the gate's name"
    )
    assert refused_name("/tmp/x.bin") == "/tmp/x.refused.bin", (
        "the sidecar's refused name must keep its extension so the reader can still "
        "tell it from the canonical file"
    )

    print(
        "selftest: every payload satisfies its gate's contract; "
        f"{len(broken)} broken variants and a padded row were rejected; a contract "
        "problem exits 1 and --diagnostics-only exits 0; a refused dump writes a "
        "`.refused` name"
    )
    return 0


# MARK: - The reference run


def report(problems, out_path, diagnostics_only=False):
    """Say what is wrong with a payload and answer the exit code for it.

    A CONTRACT problem means the dump will not satisfy the gate that reads it, so
    the run FAILS (exit 1) the way `inkling2_goldens.py` does, and the dump is
    written under a `.refused` name rather than the gate's -- the numbers are the
    expensive part and a refusal should not destroy them, but a partial dump left
    where a gate reads it makes the gate report a numeric mismatch that names the
    arithmetic instead of the non-conforming dump. `--diagnostics-only` is the
    explicit way to accept a partial artifact under the CANONICAL name on
    purpose. It used to print the same sentences, exit 0 AND keep the canonical
    name, so a run that admitted its own dump was unusable read as success to
    every caller (including a shell `&&` chain that then ran a gate on it).
    """
    for problem in problems:
        print(f"CONTRACT: {problem}")
    if not problems:
        return 0
    if diagnostics_only:
        print(
            "--diagnostics-only: the problems above are reported, not refused. This dump "
            "is a diagnostic and must not be offered to a gate case as a conformance one."
        )
        return 0
    print(
        f"REFUSING: the dump above will not satisfy its gate; writing it under "
        f"{refused_name(out_path)} so the numbers are kept without a gate reading them, and "
        "clearing the canonical name. Re-run with --diagnostics-only to accept a partial "
        "artifact on purpose."
    )
    return 1


def run(argv):
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    def add_common(sub):
        sub.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32",
                         help="float32 is the yardstick; bfloat16 reproduces the shipped dtype")
        sub.add_argument("--width", type=int, default=None,
                         help="override the logit width, if the config does not declare one")
        sub.add_argument(
            "--diagnostics-only", action="store_true",
            help="report CONTRACT problems without failing; the artifact is a diagnostic "
                 "and must not be offered to a gate case"
        )

    prompt = subparsers.add_parser(
        "prompt", help="every prompt position's top-8 and full rows"
    )
    add_common(prompt)
    prompt.add_argument("--prompt", default=DEFAULT_PROMPT)
    prompt.add_argument("--prompt-file", default=None,
                        help="the app's own rendered prompt, e.g. /tmp/inkling2_port_prompt.txt")
    prompt.add_argument("--ids", default=None, help="literal ids, comma separated")
    prompt.add_argument("--ids-file", default=None,
                        help="comma-separated ids, e.g. /tmp/inkling2_port_prompt_ids.txt")
    prompt.add_argument("--effort", type=float, default=0.0)
    prompt.add_argument("--out", default=PROMPT_JSON)
    prompt.add_argument("--full-out", default=PROMPT_FULL)

    tail = subparsers.add_parser(
        "tail", help="teacher-force the greedy continuation and dump its positions"
    )
    add_common(tail)
    tail.add_argument("--prompt", default=DEFAULT_PROMPT)
    tail.add_argument("--prompt-file", default=None)
    tail.add_argument("--ids", default=None)
    tail.add_argument("--ids-file", default=None)
    tail.add_argument("--effort", type=float, default=0.0)
    tail.add_argument("--continuation", type=int, default=DEFAULT_CONTINUATION)
    tail.add_argument("--out", default=TAIL_JSON)
    tail.add_argument("--bin-out", default=TAIL_BIN)

    greedy = subparsers.add_parser(
        "greedy", help="greedy continuations for several separated prompts"
    )
    add_common(greedy)
    greedy.add_argument("--case", action="append", default=None,
                        help="a prompt; repeat for more. Defaults to %d separated prompts"
                             % len(DEFAULT_CASES))
    greedy.add_argument("--effort", type=float, default=0.0)
    greedy.add_argument("--length", type=int, default=DEFAULT_CONTINUATION)
    greedy.add_argument("--out", default=GREEDY_JSON)

    inventory = subparsers.add_parser(
        "inventory", help="print the module tree and exit, for a case the discovery misses"
    )
    add_common(inventory)

    args = parser.parse_args(argv)

    try:
        ref = TorchReference(args.dtype, width=args.width)
    except ImportError as error:
        raise SystemExit(
            f"{error}. This half needs the pinned reference environment (`transformers` "
            "carrying `Inkling2LoopForConditionalGeneration`, plus torch) -- "
            "/tmp/inkling_venv/bin/python in the documented setup. The torch-free half is "
            "`--selftest`, which runs anywhere."
        )
    except OSError as error:
        raise SystemExit(f"{error}. The snapshot must already be present at {SNAPSHOT}.")

    print(f"width: {ref.width} logit(s) per row (the port's vocabulary, not the padded unembedding)")

    if args.command == "inventory":
        for name, module in ref.model.named_modules():
            print(f"{name or '<root>'}\t{type(module).__name__}")
        return 0

    def resolve_ids():
        """`(ids, source_text)`: the ids to run on and the text they came from.

        The text travels with them because `provenance.prompt` records it -- see
        `prompt_payload`. Literal ids have no text, so they answer `None` rather
        than a fabricated one.
        """
        if args.ids_file:
            parts = open(args.ids_file).read().strip().split(",")
            return [int(part) for part in parts if part.strip()], None
        if args.ids:
            return [int(part) for part in args.ids.split(",") if part.strip()], None
        if args.prompt_file:
            text = open(args.prompt_file).read()
            return ref.tokenize(text), text
        rendered = ref.render(args.prompt, args.effort)
        return ref.tokenize(rendered), rendered

    if args.command == "prompt":
        ids, source_text = resolve_ids()
        print(f"prompt: {len(ids)} token(s)")
        payload, rows = prompt_payload(ref, ids, source_text=source_text)
        # The reader probes `_fp32` FIRST, so an FP32 run has to write that name
        # or it is invisible to the gate it exists for.
        canonical_json = suffixed(args.out, args.dtype)
        canonical_full = suffixed(args.full_out, args.dtype)
        problems = prompt_problems(payload, ref.width, positions=len(ids))
        status = report(problems, canonical_json, args.diagnostics_only)
        # A refused run keeps its numbers under `.refused` names and clears the
        # canonical ones -- the same rule `inkling2_goldens.py` follows, so a gate
        # never reads a dump its own producer called non-conforming.
        out_path = refused_name(canonical_json) if status else canonical_json
        full = refused_name(canonical_full) if status else canonical_full
        json.dump(payload, open(out_path, "w"))
        write_npy_f32(full, rows, ref.width)
        if status:
            remove_quietly(canonical_json)
            remove_quietly(canonical_full)
        print(
            f"wrote {out_path}: {len(payload['positions'])} position(s), "
            f"{ref.width}-wide"
        )
        print(f"wrote {full}: {len(rows)} row(s) of {ref.width} float(s)")
        return status

    if args.command == "tail":
        ids, _source_text = resolve_ids()
        print(f"prompt: {len(ids)} token(s)")
        # The one-forward consistency check belongs in the CONTRACT problems, not
        # in a warning beside them: a dump whose own producer saw a stored row
        # disagree with its position is not a golden, and writing it under the
        # gate's name made the Swift port answer for the reference's arithmetic.
        consistency = []
        payload, rows = tail_payload(
            ref, ids, count=args.continuation, problems=consistency
        )
        canonical_json = suffixed(args.out, args.dtype)
        canonical_bin = suffixed(args.bin_out, args.dtype)
        canonical_index = (
            canonical_bin[: -len(".bin")] + ".index.json"
            if canonical_bin.endswith(".bin") else canonical_bin + ".index.json"
        )
        problems = tail_problems(payload, ref.width, count=args.continuation) + consistency
        status = report(problems, canonical_json, args.diagnostics_only)
        out_path = refused_name(canonical_json) if status else canonical_json
        out_bin = refused_name(canonical_bin) if status else canonical_bin
        json.dump(payload, open(out_path, "w"))
        index_path, bin_path = write_rows(out_path, out_bin, payload, rows, ref.width)
        if status:
            remove_quietly(canonical_json)
            remove_quietly(canonical_bin)
            remove_quietly(canonical_index)
        print(
            f"wrote {out_path}: {len(payload['continuation'])} continuation token(s), "
            f"{len(payload['positions'])} position row(s)"
        )
        print(f"wrote {index_path} and {bin_path}: {len(rows)} row(s) of {ref.width}")
        return status

    if args.command == "greedy":
        cases = args.case or DEFAULT_CASES
        payload = greedy_payload(ref, cases, length=args.length, effort=args.effort)
        problems = greedy_problems(payload, length=args.length)
        status = report(problems, args.out, args.diagnostics_only)
        out_path = refused_name(args.out) if status else args.out
        refuse_dtype_overwrite(out_path, ref.dtype)
        json.dump(payload, open(out_path, "w"), indent=1, ensure_ascii=False)
        if status and holds_other_dtype(args.out, ref.dtype):
            print(f"kept {args.out}: it holds another dtype's dump")
        elif status:
            remove_quietly(args.out)
        for entry in payload["cases"]:
            print(
                f"case {entry['prompt']!r}: {len(entry['ids'])} prompt token(s), "
                f"{len(entry['continuation'])} greedy token(s) {entry['continuation']}"
            )
        print(f"wrote {out_path}: {len(payload['cases'])} case(s)")
        return status

    raise SystemExit(f"unknown command {args.command}")


def main(argv):
    if "--selftest" in argv:
        return selftest()
    return run([argument for argument in argv if argument != "--selftest"])


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
