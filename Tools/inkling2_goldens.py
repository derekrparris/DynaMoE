#!/usr/bin/env python3
"""Dump the real-checkpoint goldens the Inkling 2 host-forward gate reads.

`Inkling2HostForwardTests.testTheHostForwardMatchesTheReferenceStageByStage`
skips unless `/tmp/inkling2_host_goldens.json` exists, and three conformance
gates (`blockResidual`, `middleCycle`, `relativeBias`) are `verifiedAgainstLocalDump`
on the strength of values in it. This script is the only producer of that file.
It was missing from the repository until slice 83, which meant the gates could
not be re-checked on a fresh machine -- the claim was unbacked.

What it emits, and which Swift capture each key is compared against:

    ids         the token ids the reference ran on. The gate feeds these exact
                ids through `forwardToken` one at a time.
    logits      the last position's logits, cut to the PORT's 200,058-wide
                vocabulary (the checkpoint's unembedding is padded to 201,024).
    visits      48 entries, `{physicalLayer, output}`, one per layer CALL in
                execution order; `output` is that visit's last position hidden
                state. A forward hook's call order IS execution order, and a
                core layer's successive calls through the loop are what number
                its passes, so the gate's `(physicalLayer, occurrence)`
                regrouping reads this list directly.
    messages    PASS-MAJOR: `coreLayers x (numPasses - 1)` entries, each the
                four channel reads (query, key, value, mlp) of one core layer on
                a message-carrying pass, in layer order.
    finalRead   the `attn_res.output_query` read over the whole stack.
    bias        a SEPARATE file, `/tmp/inkling2_bias_ref.json`: per visit, the
                relative position bias as `[heads][query][key]` -- the shape a
                hook on `output` of a `[batch, heads, query, key]` tensor
                produces, which is what the gate's reader indexes as
                `heads.first.last`.

Only `visits` and `logits` are captured from a binding this repo has already
proven: a forward hook on the decoder layers, the same mechanic
`Tools/inkling2_synthetic_golden.py` uses. The other three are captured from a
CANDIDATE POOL located by the names the checkpoint and the conformance ledger
publish, and then SELECTED STRUCTURALLY -- by how many times a candidate fires
in one forward, how many channels each fire carries, and where in the forward it
fires -- rather than by trusting the name alone:

    bias        fires once per call of its OWN layer, rank 3, SQUARE in query
                and key -- which is what separates it from the `rel_logits_proj`
                projection the same layer publishes, since that one fires the
                same number of times and is not square
    messages    fires `coreLayers x (passes - 1)` times, four channels per fire,
                from a model-level module
    finalRead   fires once, AFTER the last visit, at the model's hidden width

Every candidate and the reason each was accepted or rejected is printed, so a
binding can be checked instead of assumed, and `--inventory` dumps the whole
module tree for a case the patterns miss.

A MISSING capture is a FAILED run, not a smaller one. `relativeBias`,
`middleCycle` and `blockResidual` are gates the ledger marks
`verifiedAgainstLocalDump`, and a dump without the values they are checked
against leaves them asserting nothing while still reading verified. So the run
refuses (exit 1) when any of the three cannot be bound, and writes the dump
anyway so the numbers are kept; `--diagnostics-only` is the explicit partial
mode for a machine debugging the capture itself, and it says what it skipped.

Requires the pinned reference environment: `transformers` carrying
`Inkling2LoopForConditionalGeneration`, which is not in the public package. It
downloads nothing; the snapshot must already be present.

    /tmp/inkling_venv/bin/python Tools/inkling2_goldens.py
    /tmp/inkling_venv/bin/python Tools/inkling2_goldens.py --prompt "Hi" --dtype bfloat16
    /tmp/inkling_venv/bin/python Tools/inkling2_goldens.py --inventory
    /tmp/inkling_venv/bin/python Tools/inkling2_goldens.py --diagnostics-only

The torch-free half is `--selftest`, which runs the SAME discovery, selection,
emission and contract check against a fake module tree carrying the
checkpoint's own names, and asserts the payload satisfies the Swift reader's
rules -- and that a deliberately broken payload, and a decoy candidate with the
right name and the wrong shape, are both rejected. It exists because a script
that can only be exercised on a machine with the reference is a script nobody
has verified: this runs anywhere Python does.

    python3 Tools/inkling2_goldens.py --selftest
"""
import argparse
import json
import math
import os
import sys
from collections import Counter

from inkling2_snapshot import (
    resolve_file_argument,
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
# path: `inkling2RequireReferenceSnapshot` compares it with
# `inkling2SnapshotDirectory().lastPathComponent`, so the absolute path recorded
# here made every gate that reads this dump skip -- on every machine, including
# the one that produced it. The name is also the only part stable between
# machines.
SNAPSHOT_NAME = snapshot_name(SNAPSHOT)

OUT_PATH = "/tmp/inkling2_host_goldens.json"
BIAS_PATH = "/tmp/inkling2_bias_ref.json"

def refuse_dtype_overwrite(path, dtype):
    """Refuse to replace a dump whose provenance says another dtype.

    The dump paths are fixed and the Swift gates read them without checking the
    dtype, so a `--dtype bfloat16` run would silently become the float32
    yardstick they compare against.
    """
    if holds_other_dtype(path, dtype):
        with open(path) as handle:
            recorded = (json.load(handle).get("provenance") or {}).get("dtype")
        raise SystemExit(
            f"{path} holds a {recorded} dump; this run is {dtype}. "
            "Move it aside or pass a different output path."
        )


def holds_other_dtype(path, dtype):
    """Whether `path` is a dump recorded for a DIFFERENT dtype than this run's.

    The same rule `refuse_dtype_overwrite` enforces before a write, asked before
    a DELETE: a refused run clears the gate's canonical name, and clearing a
    file another dtype's run wrote would destroy the yardstick the guard above
    exists to preserve.
    """
    try:
        with open(path) as handle:
            existing = json.load(handle)
    except (OSError, ValueError):
        return False
    recorded = (existing.get("provenance") or {}).get("dtype")
    return bool(recorded) and recorded != dtype


def refused_name(path):
    """`.../x.json` -> `.../x.refused.json`, the name a refused run writes.

    The same spelling `inkling2_logits_ref.py` uses, so a reader cannot tell
    which producer made a `.refused` file. Appending to the whole path instead
    (`x.json.refused`) lost the extension and made the two disagree.
    """
    stem, extension = os.path.splitext(path)
    return stem + ".refused" + extension

DEFAULT_PROMPT = "The capital of France is"

# The name patterns candidates are pooled by. The three class names are quoted
# from the conformance ledger's own prose (`Inkling2Conformance`), so they are
# this repository's statement about the reference rather than a guess; the
# attribute spellings beside them are the checkpoint's state-dict segments,
# which `Inkling2Weights.checkpointLabel` publishes.
BIAS_PATTERNS = ("relativepositionbias", "rel_pos_bias", "rel_position_bias",
                 "rel_logits_proj")
MESSAGE_PATTERNS = ("middlecycle", "middle_cycle", "cross_pass")
FINAL_READ_PATTERNS = ("attnres", "attn_res", "attentionresidual",
                       "output_query")


# MARK: - Torch-free value plumbing
#
# Every capture funnels through these, so the reference run and the self-test
# exercise the same conversion. Accepting `detach` (torch), `tolist` (numpy) and
# plain nesting is what lets the self-test run without torch.


def _flatten(value):
    for item in value:
        if isinstance(item, (list, tuple)):
            yield from _flatten(item)
        else:
            yield item


def _plain(value):
    value = value.detach().float() if hasattr(value, "detach") else value
    return value.tolist() if hasattr(value, "tolist") else value


def as_list(value):
    """A tensor, array or nest of them, flattened to this module's floats."""
    plain = _plain(value)
    if isinstance(plain, (list, tuple)):
        return [float(x) for x in _flatten(plain)]
    return [float(plain)]


def as_row(value):
    """The LAST position's row of a hidden state.

    A hook on a decoder layer sees `[batch, position, hidden]`, or the first
    element of the layer's tuple output. Everything here is the last position,
    because that is the position whose logits the gate also compares -- the same
    slice `inkling2_synthetic_golden.py` takes as `[-1, -1]`.
    """
    plain = _plain(value[0] if isinstance(value, tuple) else value)
    while isinstance(plain, list) and plain and isinstance(plain[0], list):
        plain = plain[-1]
    return as_list(plain)


def shape_of(value):
    """The nesting depth and the length of each axis, as far as it is regular."""
    plain = _plain(value)
    dims = []
    while isinstance(plain, list):
        dims.append(len(plain))
        if not plain:
            break
        plain = plain[0]
    return dims


def as_pyramid(value, rank=3):
    """A nested tensor as nested plain lists, peeled down to `rank` axes.

    The bias module sees `[batch, heads, query, key]` and the dump wants
    `[heads][query][key]`, so the batch axis comes off. Peeling "while the axis
    is one long" would also eat a genuine single-head axis, so the stop
    condition is the target rank.
    """
    plain = _plain(value)
    while (isinstance(plain, list) and len(plain) == 1
           and isinstance(plain[0], list) and len(shape_of(plain)) > rank):
        plain = plain[0]
    return plain


# MARK: - Discovery
#
# By the names the checkpoint publishes, then by structure. Which container the
# reference hangs a name off is not something this repo can assert, so nothing
# here indexes a module path directly.


def named_modules(model):
    """`(dotted name, module)` pairs without requiring torch.

    A torch module supplies this itself; the self-test's fake tree supplies it
    too, so discovery has exactly one implementation.
    """
    if hasattr(model, "named_modules"):
        return list(model.named_modules())
    return [("", model)]


def find_text_model(model, expected_layers=None):
    """The module that owns the decoder layer list.

    `inkling2_synthetic_golden.py` reaches it as `model.model.language_model`
    and the checkpoint's state dict calls the same stack `model.llm`, so this
    looks for the STACK rather than for either spelling: the deepest module
    whose `layers` has the expected length, with ownership of `embed` breaking
    a tie.
    """
    candidates = []
    for name, module in named_modules(model):
        layers = getattr(module, "layers", None)
        if layers is None or not hasattr(layers, "__len__"):
            continue
        if expected_layers is not None and len(layers) != expected_layers:
            continue
        candidates.append(((hasattr(module, "embed"), len(name)), name, module))
    if not candidates:
        return None, None
    candidates.sort()
    _, name, module = candidates[-1]
    return name, module


def find_candidates(model, patterns):
    """Modules whose class name or dotted path names one of `patterns`."""
    hits = []
    for name, module in named_modules(model):
        haystack = f"{type(module).__name__}.{name}".lower()
        if any(pattern in haystack for pattern in patterns):
            hits.append((name, module))
    return hits


def layer_index_of(name):
    """The physical decoder layer a dotted module path belongs to, or None."""
    parts = name.split(".")
    for index, part in enumerate(parts[:-1]):
        if part == "layers":
            try:
                return int(parts[index + 1])
            except (IndexError, ValueError):
                return None
    return None


class Candidate:
    """One pooled module, and every fire it produced in the forward."""

    def __init__(self, name, module, role):
        self.name = name
        self.module = module
        self.role = role
        self.fires = []
        self.visit_mark = []

    def bind(self, visit_counter):
        def hook(module, args, kwargs, output):
            self.fires.append(output)
            self.visit_mark.append(visit_counter())
        try:
            self.module.register_forward_hook(hook, with_kwargs=True)
        except TypeError:
            # A torch without `with_kwargs` calls a hook with three arguments,
            # so registering the four-argument one above would raise on the
            # first forward -- worse than not hooking at all.
            def plain_hook(module, args, output):
                self.fires.append(output)
                self.visit_mark.append(visit_counter())
            self.module.register_forward_hook(plain_hook)

    def describe(self):
        dims = [shape_of(fire) for fire in self.fires[:1]]
        return (f"{self.name or '<root>'} [{type(self.module).__name__}] "
                f"fired {len(self.fires)}x, shape {dims[0] if dims else '--'}")


# MARK: - Capture


class Capture:
    """Hooks everything the gate reads, then selects the optional captures.

    `visits` is appended by a hook on each decoder layer in CALL order, which is
    execution order -- and a core layer's successive calls through the loop are
    what number its passes, so the gate's `(physicalLayer, occurrence)`
    regrouping reads the list directly.
    """

    def __init__(self, core_layers, passes, hidden, visits):
        self.core_layers = core_layers
        self.passes = passes
        self.hidden = hidden
        self.expected_visits = visits
        self.visits = []
        self.bias = []
        self.messages = []
        self.final_read = None
        self.bound = {}
        self.rejected = []
        self.warnings = []
        self._fires = 0

    # -- bindings -------------------------------------------------

    def bind_layers(self, text_model, label):
        layers = list(getattr(text_model, "layers", None) or [])
        for index, layer in enumerate(layers):
            def hook(module, args, kwargs, output, idx=index):
                self.visits.append({"physicalLayer": idx, "output": as_row(output)})
                self._fires += 1
            try:
                layer.register_forward_hook(hook, with_kwargs=True)
            except TypeError:
                # Three arguments without `with_kwargs`; see Candidate.bind.
                def plain_hook(module, args, output, idx=index):
                    self.visits.append({"physicalLayer": idx, "output": as_row(output)})
                    self._fires += 1
                layer.register_forward_hook(plain_hook)
        self.bound["layers"] = f"{label} ({len(layers)} layer(s))"
        return len(layers)

    def pool(self, model, patterns, role):
        candidates = []
        for name, module in find_candidates(model, patterns):
            candidate = Candidate(name, module, role)
            candidate.bind(lambda: self._fires)
            candidates.append(candidate)
        return candidates

    # -- selection -------------------------------------------------

    def select_bias(self, candidates):
        """One fire per VISIT OF ITS OWN LAYER, rank 3, SQUARE in query and key.

        A bias module hangs off a decoder layer, so it fires once for a
        non-core layer and once per loop pass for a core one -- never once per
        visit overall. The expected count therefore comes from the layer calls
        the forward actually made, which the visit records already hold, rather
        than from the schedule's total.

        Squareness is the discriminator that matters, because the same layer
        also publishes `attn.rel_logits_proj`, which the pattern pool catches
        and which fires the same number of times: its output projects to `d_rel`
        logits, so its last axis is the relative extent while its query axis is
        the prompt length, and the two coincide only by accident. A relative
        bias is square by construction. One candidate per layer is kept; a
        second that also passed is reported rather than appended, because two
        bias rows per visit is a dump the gate would mis-align in silence.
        """
        layer_calls = Counter(entry["physicalLayer"] for entry in self.visits)
        chosen = {}
        for candidate in candidates:
            layer = layer_index_of(candidate.name)
            if layer is None:
                self.rejected.append(
                    f"bias {candidate.describe()}: no `layers.<i>` in its path, so it "
                    "cannot be attributed to a physical layer"
                )
                continue
            expected = layer_calls.get(layer, 0)
            if len(candidate.fires) != expected:
                self.rejected.append(
                    f"bias {candidate.describe()}: fired {len(candidate.fires)}x, layer "
                    f"{layer} ran {expected}x"
                )
                continue
            # The hook captures the module's own OUTPUT, which for a bias is
            # `[batch, heads, query, key]` -- that rank-4 shape is what
            # `as_pyramid` exists to peel. Measuring the RAW fire here rejected
            # every real capture and left the `relativeBias` gate silently
            # un-dumped, while the self-test's rank-3 fake passed.
            dims = shape_of(as_pyramid(candidate.fires[0])) if candidate.fires else []
            if len(dims) != 3 or dims[-1] < 1:
                self.rejected.append(
                    f"bias {candidate.describe()}: not [heads][query][key]"
                )
                continue
            if dims[-1] != dims[-2]:
                self.rejected.append(
                    f"bias {candidate.describe()}: query {dims[-2]} against key "
                    f"{dims[-1]}, so it is not a square bias"
                )
                continue
            if layer in chosen:
                self.rejected.append(
                    f"bias {candidate.describe()}: layer {layer} already bound to "
                    f"{chosen[layer].name or '<root>'}"
                )
                continue
            chosen[layer] = candidate
        for layer, candidate in sorted(chosen.items()):
            for fire in candidate.fires:
                # Kept whole, so a later reader can slice a different head or a
                # different query row. The gate indexes `heads.first.last`.
                self.bias.append({"physicalLayer": layer, "bias": as_pyramid(fire)})
        self.bound["bias"] = ", ".join(
            candidate.name or "<root>" for _, candidate in sorted(chosen.items())
        ) or "NOT FOUND"
        if not self.bias:
            self.warnings.append(
                "no relative-bias module passed selection: the bias capture is omitted and "
                "`relativeBias` stays un-checked by this run"
            )

    def select_messages(self, candidates):
        """`coreLayers x (passes - 1)` fires, four channels each, model-level."""
        wanted = self.core_layers * max(0, self.passes - 1)
        if wanted <= 0:
            self.warnings.append(
                "the config declares no loop core (or one pass), so there are no "
                "cross-pass messages to capture"
            )
            self.bound["messages"] = "NOT APPLICABLE"
            return
        accepted = []
        for candidate in candidates:
            if layer_index_of(candidate.name) is not None:
                # A per-layer module cannot own the whole pass's reads.
                continue
            if len(candidate.fires) != wanted:
                self.rejected.append(
                    f"messages {candidate.describe()}: {wanted} fire(s) expected"
                )
                continue
            channels = self._channels(candidate.fires[0])
            if channels is None:
                self.rejected.append(
                    f"messages {candidate.describe()}: a fire is not four channels"
                )
                continue
            accepted.append(candidate)
        for candidate in accepted[:1]:
            for fire in candidate.fires:
                self.messages.append(self._channels(fire))
        self.bound["messages"] = ", ".join(c.name or "<root>" for c in accepted[:1]) or "NOT FOUND"
        if not self.messages:
            self.warnings.append(
                "no message module passed selection: the message capture is omitted and "
                "`middleCycle` stays un-checked by this run"
            )

    def _channels(self, fire):
        items = list(fire) if isinstance(fire, (tuple, list)) else [fire]
        if len(items) != 4:
            # A container that returns the four reads stacked: reduce along the
            # axis of extent four, if there is exactly one.
            dims = shape_of(items[0])
            if dims.count(4) != 1:
                return None
            axis = dims.index(4)
            items = [items[0].select(axis, index) if hasattr(items[0], "select")
                     else _select(items[0], axis, index) for index in range(4)]
        rows = [as_row(item) for item in items]
        if any(not row for row in rows):
            return None
        return rows

    def select_final_read(self, candidates):
        """One fire, after the last visit, at the model's hidden width."""
        accepted = []
        for candidate in candidates:
            if layer_index_of(candidate.name) is not None:
                continue
            if len(candidate.fires) != 1:
                self.rejected.append(
                    f"finalRead {candidate.describe()}: one fire expected"
                )
                continue
            if candidate.visit_mark and candidate.visit_mark[0] < self.expected_visits:
                self.rejected.append(
                    f"finalRead {candidate.describe()}: fired before the last visit "
                    f"({candidate.visit_mark[0]} of {self.expected_visits})"
                )
                continue
            row = as_row(candidate.fires[0])
            if len(row) != self.hidden:
                self.rejected.append(
                    f"finalRead {candidate.describe()}: {len(row)} wide, hidden is {self.hidden}"
                )
                continue
            accepted.append(candidate)
        if accepted:
            self.final_read = as_row(accepted[-1].fires[0])
        self.bound["finalRead"] = ", ".join(c.name or "<root>" for c in accepted) or "NOT FOUND"
        if self.final_read is None:
            self.warnings.append(
                "no final-read module passed selection: the capture is omitted and "
                "`blockResidual` stays un-checked by this run"
            )


def _select(value, axis, index):
    """`tensor.select(axis, index)` for plain nesting, which is what the self-test has."""
    if axis == 0:
        return value[index]
    return [_select(item, axis - 1, index) for item in value]


# MARK: - The reader contract
#
# A transcription of what the Swift reader requires, kept as a function so both a
# real run (before it writes) and the self-test can hold a payload to it: a dump
# that would fail the gate is worth knowing about at the producer.


def trim_logits(logits, width):
    """One reference row cut to the port's vocabulary.

    The checkpoint pads its unembedding to `vocab_size` while the port emits
    `unpadded_vocab_size`, so an untrimmed dump ranks over ids the graph can
    never produce. A row NARROWER than the port is refused rather than padded:
    the reference then answers fewer logits than the graph, and padding would
    hide a configuration disagreement behind zeros.
    """
    if not width:
        return logits
    if len(logits) < width:
        raise SystemExit(
            f"the reference answered {len(logits)} logits, the port emits {width}: "
            "a narrower reference is a configuration disagreement, not something to pad"
        )
    return logits[:width]


def provenance_problems(payload, problems):
    """The dump's own identity, which every gate reads before a number.

    `inkling2RequireReferenceSnapshot` compares `provenance.snapshot` with a
    directory's LAST PATH COMPONENT, so a dump recording the absolute path (or no
    provenance at all) is refused by the gate that reads it -- on every machine,
    including the one that produced it. Three `verifiedAgainstLocalDump` gates sat
    unverified in exactly that shape, and the contract check below could not see
    it because it cross-checked key SETS and never this value.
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


def _non_finite(values):
    """The entries of a numeric row that are not finite numbers.

    A NaN passes every other check here (it IS a float, and every comparison
    with it is False), and then `json.dump` writes the literal `NaN`, which the
    Swift gates cannot parse -- so their `try?` turns one bad reference value
    into a SKIP, which reads as "not run" rather than "wrong".
    """
    return [
        value for value in values
        if not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(value)
    ]


def contract_problems(payload, bias_payload=None, vocabulary=None,
                      visits=48, expected_layers=24, core_layers=12, passes=3,
                      require_captures=True):
    """Everything this dump owes the Swift gate, by name.

    `require_captures` is the difference between a conformance artifact and a
    diagnostic one. With it on -- the default -- the three captures the
    `verifiedAgainstLocalDump` gates read are REQUIRED: a dump that omits one
    leaves that gate asserting nothing while still reading verified, which is
    the shape that hid four device cases behind `XCTSkip` in slice 82. Turning
    it off is `--diagnostics-only`, and the caller prints what was skipped.
    """
    problems = []
    provenance_problems(payload, problems)

    ids = payload.get("ids")
    if not isinstance(ids, list) or not ids or not all(isinstance(i, int) for i in ids):
        problems.append("ids must be a non-empty list of ints")

    logits = payload.get("logits")
    if not isinstance(logits, list) or not logits:
        problems.append("logits must be a non-empty list")
    elif _non_finite(logits):
        problems.append("logits carries a non-finite value, so no row can be ranked from it")
    elif vocabulary is not None and len(logits) != vocabulary:
        problems.append(f"logits is {len(logits)} wide, the vocabulary is {vocabulary}")

    entries = payload.get("visits")
    if not isinstance(entries, list) or len(entries) != visits:
        problems.append(f"visits must hold {visits} entries")
    else:
        for index, entry in enumerate(entries):
            if not isinstance(entry, dict) or "physicalLayer" not in entry or "output" not in entry:
                problems.append(f"visit {index} is not {{physicalLayer, output}}")
                break
            if not isinstance(entry["physicalLayer"], int):
                problems.append(f"visit {index} physicalLayer is not an int")
                break
            if not isinstance(entry["output"], list) or not entry["output"]:
                problems.append(f"visit {index} output is not a non-empty list")
                break
            if _non_finite(entry["output"]):
                problems.append(f"visit {index} output carries a non-finite value")
                break
        # The gate counts each layer's occurrences in dump order to recover the
        # pass, so every core layer must appear exactly `passes` times and every
        # other layer once. A missing call is a visit compared against the wrong
        # slot -- a failure no value comparison can attribute.
        counts = {}
        for entry in entries:
            if isinstance(entry, dict) and isinstance(entry.get("physicalLayer"), int):
                counts[entry["physicalLayer"]] = counts.get(entry["physicalLayer"], 0) + 1
        for layer, count in sorted(counts.items()):
            if count not in (1, passes):
                problems.append(
                    f"layer {layer} was called {count} times; a layer is once or {passes} times"
                )
        if len(counts) != expected_layers:
            problems.append(
                f"{len(counts)} distinct layer(s) captured, the checkpoint has {expected_layers}"
            )

    messages = payload.get("messages")
    if messages:
        wanted = core_layers * max(0, passes - 1)
        if len(messages) != wanted:
            problems.append(f"messages holds {len(messages)} entries, pass-major wants {wanted}")
        for index, entry in enumerate(messages):
            if not isinstance(entry, list) or len(entry) != 4:
                problems.append(f"message entry {index} is not four channels")
                break
            if not all(isinstance(channel, list) and channel for channel in entry):
                problems.append(f"message entry {index} has an empty channel")
                break
            bad = next(
                (channel for channel, values in enumerate(entry) if _non_finite(values)),
                None,
            )
            if bad is not None:
                problems.append(f"message entry {index} channel {bad} carries a non-finite value")
                break
    elif require_captures and core_layers * max(0, passes - 1) > 0:
        problems.append(
            "the messages capture is missing: `middleCycle` is checked against it"
        )

    final_read = payload.get("finalRead")
    if final_read is not None and (not isinstance(final_read, list) or not final_read):
        problems.append("finalRead is present but not a non-empty list")
    elif final_read and _non_finite(final_read):
        problems.append("finalRead carries a non-finite value")
    elif require_captures and not final_read:
        problems.append(
            "the finalRead capture is missing: `blockResidual` is checked against it"
        )

    if bias_payload is None:
        if require_captures:
            problems.append("the bias capture is missing: `relativeBias` is checked against it")
    else:
        # The bias file is its OWN gate input, so it carries its own provenance --
        # it was written without one, and `relativeBias` therefore skipped on
        # every machine that ever ran it.
        provenance_problems(bias_payload, problems)
        bias_visits = bias_payload.get("visits")
        if not isinstance(bias_visits, list) or not bias_visits:
            problems.append("bias visits must be a non-empty list")
        else:
            if len(bias_visits) != len(entries or []):
                problems.append(
                    f"the bias dump holds {len(bias_visits)} visit(s) against "
                    f"{len(entries or [])}: the gate regroups both by (layer, "
                    "occurrence), so they must align"
                )
            for index, entry in enumerate(bias_visits):
                heads = entry.get("bias") if isinstance(entry, dict) else None
                if not isinstance(heads, list) or not heads:
                    problems.append(f"bias visit {index} has no heads")
                    break
                head0 = heads[0]
                if not isinstance(head0, list) or not head0:
                    problems.append(f"bias visit {index} head 0 has no query rows")
                    break
                if not isinstance(head0[-1], list) or not head0[-1]:
                    problems.append(f"bias visit {index} last query row is not a row")
                    break
                # Every head, every row, not just head 0's last one: one NaN
                # anywhere makes the whole dump unparseable for the Swift gate,
                # which then SKIPS as if it had never been run.
                bad = next(
                    (
                        (head_index, row_index)
                        for head_index, head in enumerate(heads)
                        if isinstance(head, list)
                        for row_index, row in enumerate(head)
                        if not isinstance(row, list) or _non_finite(row)
                    ),
                    None,
                )
                if bad is not None:
                    problems.append(
                        f"bias visit {index} head {bad[0]} row {bad[1]} is not a finite row"
                    )
                    break
    return problems


# MARK: - Reference run


def render_prompt(prompt, effort):
    """The prompt, rendered by the checkpoint's own template.

    The gate never asserts the wording -- it feeds `ids` through the graph -- so
    this uses the template directly rather than reproducing the Swift renderer,
    which the prompt and tool suites already compare against that template. A
    tokenizer disagreement here changes which prompt is measured, never whether
    the measurement is sound.
    """
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(SNAPSHOT)
    messages = [{"role": "user", "content": prompt}]
    try:
        text = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False, reasoning_effort=effort,
        )
    except TypeError:
        text = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False
        )
    return text, tokenizer(text, add_special_tokens=False)["input_ids"]


def _get(container, name):
    """A config field, from a mapping or an attribute, whichever the object is."""
    if container is None:
        return None
    if isinstance(container, dict):
        return container.get(name)
    return getattr(container, name, None)


def _holders(config):
    """The text tower first, then the root.

    The port reads these settings out of `text_config` (which for the flat
    `inference/config.json` shape IS the root), so a config that carries both
    spellings must resolve the way the engine does. The checkpoint publishes
    only the nested form, so this ordering changes nothing today -- it is here
    so a config change cannot silently re-point it.
    """
    return (_get(config, "text_config"), config)


def _configured(config, attribute, default=None):
    for holder in _holders(config):
        value = _get(holder, attribute)
        if value is not None:
            return value
    return default


def _loop_field(config, names, default):
    """A loop setting, with the port's own precedence.

    `Inkling2Config.decode` reads `loop_config.<name>` first and falls back to
    the flat `loop_*` spelling, so a dump has to count the same schedule the
    engine does. Reading only one spelling would size `visits` from a default
    while the model ran three passes.
    """
    for holder in _holders(config):
        loop = _get(holder, "loop_config")
        for name in names:
            value = _get(loop, name)
            if isinstance(value, int):
                return value
        for name in names:
            value = _get(holder, name)
            if isinstance(value, int):
                return value
    return default


def run_reference(argv):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--prompt-file", default=None,
                        help="read the prompt text from a file instead of --prompt")
    parser.add_argument("--ids", default=None,
                        help="literal token ids, comma separated: skips tokenizing")
    parser.add_argument("--effort", type=float, default=0.0)
    parser.add_argument("--width", type=int, default=None,
                        help="logit width to trim to when the config declares no vocabulary size")
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32",
                        help="float32 is the yardstick; bfloat16 reproduces the shipped dtype")
    parser.add_argument("--out", default=OUT_PATH)
    parser.add_argument("--bias-out", default=BIAS_PATH)
    parser.add_argument("--inventory", action="store_true",
                        help="print the module tree and exit, for a case the patterns miss")
    parser.add_argument("--diagnostics-only", action="store_true",
                        help="keep going when a required capture cannot be bound: the dump is "
                             "diagnostics, not a conformance artifact, and the run says what "
                             "it skipped instead of refusing")
    args = parser.parse_args(argv)

    try:
        import torch
        from transformers import AutoConfig, Inkling2LoopForConditionalGeneration
    except ImportError as error:
        raise SystemExit(
            f"{error}. This half needs the pinned reference environment "
            "(`transformers` carrying `Inkling2LoopForConditionalGeneration`, plus "
            "torch) -- /tmp/inkling_venv/bin/python in the documented setup. The "
            "torch-free half is `--selftest`, which runs anywhere."
        )

    dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16}[args.dtype]

    if args.inventory:
        model = Inkling2LoopForConditionalGeneration.from_pretrained(
            SNAPSHOT, dtype=torch.float32, device_map="cpu", low_cpu_mem_usage=True
        )
        for name, module in named_modules(model):
            print(f"{name or '<root>'}\t{type(module).__name__}")
        return 0

    if args.ids:
        ids = [int(part) for part in args.ids.split(",") if part.strip()]
        text = None
    else:
        source = open(resolve_file_argument(args.prompt_file, "--prompt-file")).read() \
            if args.prompt_file else args.prompt
        text, ids = render_prompt(source, args.effort)
    print(f"prompt: {len(ids)} token(s)")

    config = AutoConfig.from_pretrained(SNAPSHOT)
    model = Inkling2LoopForConditionalGeneration.from_pretrained(
        SNAPSHOT, dtype=dtype, device_map="cpu", low_cpu_mem_usage=True
    )
    model.eval()

    print(
        f"dtype: {args.dtype}. The reference loads the packed expert banks and "
        "dequantizes them in the load dtype, so a float32 dump is the yardstick "
        "for RANKING and the named intermediates; an elementwise bar against a "
        "bfloat16 dump asserts the dump's own rounding."
    )

    hidden = int(_configured(config, "hidden_size", 0)) or 0
    layer_count = int(_configured(config, "num_hidden_layers", 0)) or 0
    # The width the PORT emits, which is what the dump must carry. The
    # checkpoint's unembedding is padded to `vocab_size` (201,024 here) while
    # `Inkling2Forward.rawLogits` asserts `unpadded_vocab_size` (200,058) and
    # `Inkling2LogicTests` asserts this dump is that wide -- so an untrimmed row
    # fails the gate's FIRST assertion with a number that reads like a
    # conformance problem. Slice 84 found this; see `inkling2_logits_ref.py`.
    logit_width = (
        args.width
        or int(_configured(config, "unpadded_vocab_size", 0))
        or int(_configured(config, "vocab_size", 0))
        or 0
    )
    if not logit_width:
        # Falling back to `len(logits)` compared the row with itself: the check
        # passed on exactly the padded row it exists to reject, and the gate
        # then failed on its first assertion with nothing saying why.
        raise SystemExit(
            "the config declares neither `unpadded_vocab_size` nor `vocab_size`, so the "
            "logit width is unknown. Pass --width and say which width the port emits."
        )
    passes = _loop_field(config, ("num_passes", "loop_num_passes"), 1)
    core_start = _loop_field(config, ("core_start", "loop_layer_index_start"), 0)
    core_end = _loop_field(config, ("core_end", "loop_layer_index_end"), layer_count)
    core_layers = max(0, core_end - core_start)
    expected_visits = layer_count + core_layers * max(0, passes - 1)

    label, text_model = find_text_model(model, layer_count or None)
    if text_model is None:
        raise SystemExit(
            "no module owns a `layers` stack, so nothing was hooked. Re-run with "
            "--inventory and extend the discovery, rather than guessing: "
            + ", ".join(name or "<root>" for name, _ in named_modules(model)[:12])
        )

    capture = Capture(core_layers, passes, hidden, expected_visits)
    capture.bind_layers(text_model, label)
    bias_pool = capture.pool(model, BIAS_PATTERNS, "bias")
    message_pool = capture.pool(model, MESSAGE_PATTERNS, "messages")
    final_pool = capture.pool(model, FINAL_READ_PATTERNS, "finalRead")

    with torch.no_grad():
        out = model(torch.tensor([ids]))

    # Selection is structural and therefore happens AFTER the forward: the fire
    # counts and shapes are what decide, not the name.
    capture.select_bias(bias_pool)
    capture.select_messages(message_pool)
    capture.select_final_read(final_pool)

    logits = trim_logits(as_list(out.logits[0, -1]), logit_width)
    payload = {
        "ids": list(ids),
        "logits": logits,
        "visits": capture.visits,
        "messages": capture.messages,
        "finalRead": capture.final_read if capture.final_read is not None else [],
        "provenance": {
            "snapshot": SNAPSHOT_NAME,
            "dtype": args.dtype,
            "prompt": text,
            "bound": capture.bound,
            "rejected": capture.rejected,
            "warnings": capture.warnings,
        },
    }

    for kind in ("layers", "bias", "messages", "finalRead"):
        print(f"bound {kind}: {capture.bound.get(kind, 'NOT BOUND')}")
    for rejection in capture.rejected:
        print(f"  rejected {rejection}")
    for warning in capture.warnings:
        print(f"WARNING: {warning}")

    # One payload for the contract check and for the file it describes. They were
    # built twice and drifted: the check was handed a bare {"visits": ...} while
    # the file carried provenance, so `provenance_problems` reported every real
    # bias capture as broken and the run refused (writing `.refused` names and
    # deleting the canonical dumps) on the machine that produced it.
    bias_payload = None
    if capture.bias:
        bias_payload = {
            "visits": capture.bias,
            "provenance": {
                "snapshot": SNAPSHOT_NAME,
                "dtype": args.dtype,
                "prompt": text,
            },
        }

    problems = contract_problems(
        payload,
        bias_payload=bias_payload,
        vocabulary=logit_width,
        visits=expected_visits,
        expected_layers=layer_count,
        core_layers=core_layers,
        passes=passes,
        require_captures=not args.diagnostics_only,
    )
    for problem in problems:
        print(f"CONTRACT: {problem}")
    if problems and args.diagnostics_only:
        print(
            "--diagnostics-only: the problems above are reported, not refused. This dump "
            "is a diagnostic and must not be offered to a gate case as a conformance one."
        )
    elif problems:
        print(
            "REFUSING: a missing capture leaves a `verifiedAgainstLocalDump` gate asserting "
            "nothing, so this run is a failure. The dump is written under a `.refused` name so "
            "the numbers are kept without a gate reading them; re-run with --diagnostics-only "
            "to accept a partial artifact on purpose."
        )

    # A refused run keeps its numbers but NOT the gate's names: a partial dump
    # left where a gate reads it is a gate asserting nothing while still
    # reading verified. The canonical names are cleared for the same reason the
    # stale bias dump is removed below -- an older run's numbers are not this
    # run's either.
    refused = bool(problems) and not args.diagnostics_only
    # Resolved ONCE, before any use: the write, the dtype guard and the removal
    # below all have to name the same file, and `--out /tmp` or a `~` the shell
    # did not expand used to fail inside `open()` with an error naming neither
    # the argument nor the tool.
    args.out = resolve_file_argument(args.out, "--out")
    args.bias_out = resolve_file_argument(args.bias_out, "--bias-out")
    out_path = refused_name(args.out) if refused else args.out
    refuse_dtype_overwrite(out_path, args.dtype)
    with open(out_path, "w") as handle:
        json.dump(payload, handle)
    print(f"wrote {out_path}: {len(payload['visits'])} visit(s), {len(logits)} logit(s), "
          f"{len(payload['messages'])} message entry(ies)")
    if refused:
        # The canonical name is cleared so a partial dump is never read as
        # verified -- but NOT when it belongs to another dtype: that dump is a
        # different run's yardstick, and the guard above exists to keep it. Only
        # the refused path was checked before.
        if holds_other_dtype(args.out, args.dtype):
            print(f"kept {args.out}: it holds another dtype's dump")
        else:
            try:
                os.remove(args.out)
            except OSError:
                pass

    bias_path = refused_name(args.bias_out) if refused else args.bias_out
    if bias_payload:
        refuse_dtype_overwrite(bias_path, args.dtype)
        with open(bias_path, "w") as handle:
            # The same payload the contract check above judged. The provenance
            # is not decoration: `relativeBias`'s gate asks this file the same
            # question it asks the logits dump before comparing a number, and a
            # bias dump with none was skipped by every reader -- leaving the gate
            # reading `verifiedAgainstLocalDump` while asserting nothing. `dtype`
            # and `prompt` are recorded for parity with the other artifact from
            # the same run.
            json.dump(bias_payload, handle)
        print(f"wrote {bias_path}: {len(capture.bias)} bias row(s)")
        if refused:
            if holds_other_dtype(args.bias_out, args.dtype):
                print(f"kept {args.bias_out}: it holds another dtype's dump")
            else:
                try:
                    os.remove(args.bias_out)
                except OSError:
                    pass
    else:
        print(f"no bias capture, so {args.bias_out} was not written")
        # ... and the PREVIOUS run's file is removed. It is another run's numbers
        # under the name this run's gate reads, so leaving it made a MISSING
        # capture fail as a numeric mismatch (`XCTUnwrap` succeeded on the stale
        # file and the comparison then disagreed) -- the failure pointing at the
        # arithmetic when the capture was the problem.
        # The same dtype rule as above: a stale dump of THIS run's dtype is
        # another run's numbers under this gate's name, but another dtype's is a
        # yardstick this run must not clear.
        if holds_other_dtype(args.bias_out, args.dtype):
            print(f"kept {args.bias_out}: it holds another dtype's dump")
        else:
            try:
                os.remove(args.bias_out)
                print(f"removed the stale {args.bias_out} from an earlier run")
            except OSError:
                pass
    return 1 if problems and not args.diagnostics_only else 0


# MARK: - Self-test
#
# A fake module tree carrying the checkpoint's own names, so discovery, selection,
# emission and the contract check all run on any machine. It is not a model:
# every value is a constant, which is enough to prove the shapes, the key names,
# the per-layer call counting, the bias bridging and the structural selection.


class FakeModule:
    """A module tree with torch's own name semantics: a dotted path is derived
    when it is asked for, not stored when the child is attached.

    That is not pedantry. `_fake_model` builds the layer stack before attaching
    it, so an eagerly-stored name would leave every layer called `0.attn...`
    while the real tree calls it `model.language_model.layers.0.attn...`, and a
    discovery rule keyed on the path would be tested against a shape no real
    model has.
    """

    def __init__(self, parameters=()):
        self._params = list(parameters)
        self._children = {}
        self._hook = None

    def add(self, attribute, module):
        self._children[attribute] = module
        return module

    def __getattr__(self, attribute):
        children = self.__dict__.get("_children", {})
        if attribute in children:
            return children[attribute]
        raise AttributeError(attribute)

    def __len__(self):
        return len(self._children)

    def __iter__(self):
        return iter(self._children.values())

    def __getitem__(self, index):
        return list(self._children.values())[index]

    def named_modules(self, prefix=""):
        yield prefix, self
        for attribute, child in self._children.items():
            path = f"{prefix}.{attribute}" if prefix else attribute
            yield from child.named_modules(path)

    def named_parameters(self, prefix=""):
        for name in self._params:
            yield (f"{prefix}.{name}" if prefix else name), None
        for attribute, child in self._children.items():
            path = f"{prefix}.{attribute}" if prefix else attribute
            yield from child.named_parameters(path)

    def register_forward_hook(self, hook, with_kwargs=False):
        self._hook = hook

    def fire(self, output):
        if self._hook is not None:
            self._hook(self, (), {}, output)
        return output


class RelativePositionBiasModule(FakeModule):
    pass


class MiddleCycleModule(FakeModule):
    pass


class AttentionResidualModule(FakeModule):
    pass


class DecoyModule(FakeModule):
    """Right name, wrong structure: the selection must reject it."""


def _fake_model(layers=24, core=(6, 18), passes=3, hidden=8, heads=2, positions=5):
    """The published schedule's SHAPE, at widths small enough to eyeball."""
    root = FakeModule()
    wrapper = root.add("model", FakeModule())
    text = wrapper.add("language_model", FakeModule(parameters=[
        "middle_cycle_cross_pass_queries", "middle_cycle_cross_pass_kv_queries",
    ]))
    text.add("embed", FakeModule(parameters=["weight"]))
    text.add("norm", FakeModule(parameters=["weight"]))

    # The message reader: the only module that both names the anchor and fires
    # once per core layer per message-carrying pass.
    messages = text.add("middle_cycle", MiddleCycleModule())

    # The final read, which fires once AFTER the last layer call.
    attn_res = text.add("attn_res", FakeModule(parameters=["output_query"]))
    final_read = attn_res.add("output_read", AttentionResidualModule())

    stack = FakeModule()
    for index in range(layers):
        layer = stack.add(str(index), FakeModule())
        attention = layer.add("attn", FakeModule(parameters=["q_l2_clip.scale"]))
        attention.add("rel_pos_bias", RelativePositionBiasModule(
            parameters=["rel_logits_proj.proj"]
        ))
        # A decoy that matches the bias pattern by NAME -- the anchor's own last
        # segment is `rel_logits_proj` -- and is shaped wrong. A selection that
        # trusted the name would take it.
        attention.add("rel_logits_proj", DecoyModule())
        # A second SQUARE candidate at layer 0, matching the pattern by name: the
        # one-per-layer rule has to retire it, because two bias rows for one
        # visit is a dump the gate would mis-align in silence.
        attention.add("rel_pos_bias_alias", RelativePositionBiasModule())
        layer.add("mlp", FakeModule(parameters=["gate.weight"]))
    text.add("layers", stack)
    # A decoy at the message and final-read anchors too, firing the wrong number
    # of times with the wrong shape.
    text.add("middle_cycle_scratch", DecoyModule())
    text.add("attn_res_notes", DecoyModule())

    def run():
        """One forward: the published call order, pass by pass."""
        row = [0.25] * hidden
        for index in range(layers):
            is_core = core[0] <= index < core[1]
            for pass_index in range(passes if is_core else 1):
                if is_core and pass_index > 0:
                    # Four channels, one fire per core layer per pass.
                    messages.fire([[[float(pass_index), float(index), float(c)]] for c in range(4)])
                layer = stack[index]
                bias = [[[float(q + k) for k in range(positions)]
                         for q in range(positions)] for _ in range(heads)]
                if index == 0 and pass_index == 0:
                    # Two decoys at the bias anchor, each wrong in one way.
                    # `rel_logits_proj` is the projection the same layer
                    # publishes: it fires the right number of times and is
                    # NOT square (query rows against `d_rel` logits), which is
                    # exactly the case squareness exists to separate. The alias
                    # is square and correct in every way, so only the
                    # one-per-layer rule can retire it.
                    # Rank 4, `[batch, heads, query, key]`, exactly what the
                    # real hook sees -- a rank-3 fake is what let the selector's
                    # rank check stay wrong.
                    layer.attn.rel_logits_proj.fire(
                        [[[[0.5] * (positions - 2) for _ in range(positions)]
                          for _ in range(heads)]]
                    )
                    layer.attn.rel_pos_bias_alias.fire([bias])
                layer.attn.rel_pos_bias.fire([bias])
                layer.fire([[[row for _ in range(positions)]]])
        final_read.fire([[[row for _ in range(positions)]]])

    return root, text, stack, messages, final_read, run


READER_PATH = "DynaMoE/DynaMoETests/Inkling2LogicTests.swift"
READER_CLASS = "final class Inkling2HostForwardTests"
PAYLOAD_KEYS = {"ids", "logits", "visits", "messages", "finalRead"}
BIAS_KEYS = {"visits"}


def reader_keys():
    """The keys `Inkling2HostForwardTests` actually indexes, read from its source.

    The contract above is a transcription, and a transcription drifts. This
    makes the pair self-checking in the only direction that matters: if the
    reader starts indexing a key this tool does not emit -- or stops indexing one
    it does -- the self-test says so instead of the gate failing later on a
    machine that has the reference.

    Returns `(keys, bias_keys)` for the dump and the bias dump. Raises
    `LookupError` when the source cannot be found, which the caller turns into a
    printed skip rather than a failure: the tool is still useful copied
    elsewhere.
    """
    import re

    root = os.path.dirname(os.path.abspath(__file__))
    while True:
        candidate = os.path.join(root, READER_PATH)
        if os.path.exists(candidate):
            break
        parent = os.path.dirname(root)
        if parent == root:
            raise LookupError(f"no {READER_PATH} above {__file__}")
        root = parent
    text = open(candidate).read()
    start = text.find(READER_CLASS)
    if start < 0:
        raise LookupError(f"{READER_PATH} has no `{READER_CLASS}`")
    body = text[start:]
    for terminator in ("\nfinal class ", "\n// MARK: -"):
        index = body.find(terminator, 1)
        if index > 0:
            body = body[:index]
            break
    return (
        set(re.findall(r'dumped\["([A-Za-z_]+)"\]', body)),
        set(re.findall(r'biasRoot\["([A-Za-z_]+)"\]', body)),
    )


def _drop_last_call(visits, layer):
    """`visits` with one of `layer`'s calls removed: a loop pass gone missing."""
    dropped = False
    kept = []
    for entry in reversed(visits):
        if not dropped and entry["physicalLayer"] == layer:
            dropped = True
            continue
        kept.append(entry)
    return list(reversed(kept))


def selftest():
    layers, core, passes, hidden, heads, positions = 24, (6, 18), 3, 8, 2, 5
    root, text, _stack, _messages, _final, run = _fake_model(
        layers, core, passes, hidden, heads, positions
    )

    found_label, found = find_text_model(root, layers)
    assert found is text, f"found the text model at {found_label!r}, not the language model"

    core_layers = core[1] - core[0]
    expected_visits = layers + core_layers * (passes - 1)

    capture = Capture(core_layers, passes, hidden, expected_visits)
    capture.bind_layers(found, found_label)
    bias_pool = capture.pool(root, BIAS_PATTERNS, "bias")
    message_pool = capture.pool(root, MESSAGE_PATTERNS, "messages")
    final_pool = capture.pool(root, FINAL_READ_PATTERNS, "finalRead")

    run()

    capture.select_bias(bias_pool)
    capture.select_messages(message_pool)
    capture.select_final_read(final_pool)

    # The core captures.
    assert len(capture.visits) == expected_visits, (
        f"{len(capture.visits)} visit(s) captured, the schedule has {expected_visits}"
    )
    assert len(capture.bias) == expected_visits, (
        f"{len(capture.bias)} bias row(s) against {expected_visits} visit(s)"
    )
    assert len(capture.messages) == core_layers * (passes - 1), (
        f"{len(capture.messages)} message entr(ies), the dump wants "
        f"{core_layers * (passes - 1)}"
    )
    assert capture.final_read == [0.25] * hidden, capture.final_read

    # The selection must have refused the decoys that carry the right name and
    # the wrong structure -- that is the property the whole design rests on, so
    # it is asserted rather than observed.
    rejections = " | ".join(capture.rejected)
    assert "rel_logits_proj" in rejections, (
        "the bias selection accepted the decoy: " + rejections
    )
    bound_bias = [name for name in capture.bound["bias"].split(", ") if name]
    assert len(bound_bias) == layers, (
        f"bias bound {len(bound_bias)} module(s), not one per layer: {capture.bound['bias']!r}"
    )
    assert all("rel_pos_bias" in name for name in bound_bias), capture.bound["bias"]
    assert "not a square bias" in rejections, (
        "the projection was not rejected on squareness: " + rejections
    )
    assert "already bound" in rejections, (
        "the second square candidate was not retired by the one-per-layer rule: " + rejections
    )
    assert "middle_cycle_scratch" not in capture.bound["messages"], capture.bound
    assert "attn_res_notes" not in capture.bound["finalRead"], capture.bound

    provenance = {"snapshot": SNAPSHOT_NAME, "dtype": "float32", "prompt": "selftest"}
    payload = {
        "ids": [1, 2, 3],
        "logits": [0.5] * 1024,
        "visits": capture.visits,
        "messages": capture.messages,
        "finalRead": capture.final_read,
        "provenance": provenance,
    }
    bias_payload = {"visits": capture.bias, "provenance": provenance}

    problems = contract_problems(
        payload, bias_payload=bias_payload, vocabulary=1024,
        visits=expected_visits, expected_layers=layers, core_layers=core_layers,
        passes=passes,
    )
    assert not problems, "; ".join(problems)

    # The pass number the gate recovers: it counts each layer's occurrences in
    # dump order, so the Nth call of a core layer is the Nth pass. Reordering
    # the LIST is therefore harmless (a stable sort by layer keeps each layer's
    # own order) and only a MISSING or DOUBLED call can move a pass -- which is
    # what the occurrence check above and this recount both reject.
    seen = Counter()
    for entry in capture.visits:
        seen[entry["physicalLayer"]] += 1
    for layer in range(core[0], core[1]):
        assert seen[layer] == passes, f"core layer {layer} appeared {seen[layer]} times"
    for layer in list(range(0, core[0])) + list(range(core[1], layers)):
        assert seen[layer] == 1, f"non-core layer {layer} appeared {seen[layer]} times"

    # The checker must not be vacuous: each of these is a defect the gate would
    # report, so a checker that accepted them would be testing nothing.
    broken = [
        ("a missing visit", {**payload, "visits": payload["visits"][:-1]}, bias_payload, 1024),
        ("the wrong vocabulary", payload, bias_payload, 2048),
        ("a message that is not four channels",
         {**payload, "messages": [[[0.0]] * 3] * len(payload["messages"])}, bias_payload, 1024),
        ("a bias visit with no head",
         payload, {"visits": [{"physicalLayer": 0, "bias": []}], "provenance": provenance},
         1024),
        ("empty ids", {**payload, "ids": []}, bias_payload, 1024),
        ("a core layer that lost a loop pass",
         {**payload, "visits": _drop_last_call(payload["visits"], core[0])},
         bias_payload, 1024),
        # The three a `verifiedAgainstLocalDump` gate reads. A dump that omits one
        # used to satisfy this check, which is how the Swift cases' `if !…isEmpty`
        # guards left the gates asserting nothing while still reading verified.
        ("a dump with no message capture", {**payload, "messages": []}, bias_payload, 1024),
        ("a dump with no final read", {**payload, "finalRead": []}, bias_payload, 1024),
        ("a dump with no bias capture", payload, None, 1024),
        # Provenance, which every gate reads before a number: the producers wrote
        # the absolute snapshot PATH (and, for the bias file, nothing at all), so
        # all four consumers skipped on every machine while this check passed.
        ("a dump recording the snapshot path",
         {**payload, "provenance": {**provenance, "snapshot": SNAPSHOT}}, bias_payload, 1024),
        ("a dump with no provenance", {**payload, "provenance": {}}, bias_payload, 1024),
        ("a bias dump with no provenance", payload, {"visits": capture.bias}, 1024),
        # A NaN is a float and every comparison with it is False, so it passes
        # every other check here and `json.dump` then writes the literal `NaN`,
        # which the Swift gates cannot parse -- their `try?` turns it into a
        # SKIP, i.e. "not run" rather than "wrong".
        ("a logit that is not finite",
         {**payload, "logits": [float("nan")] + payload["logits"][1:]}, bias_payload, 1024),
    ]
    # The padding rule itself, which `contract_problems` can only see if it is
    # told the port's width: the padded row is trimmed, a zero width is a
    # no-op, and a narrower reference is refused rather than padded.
    assert trim_logits([1.0] * 12, 10) == [1.0] * 10, "a padded row was not trimmed"
    assert trim_logits([1.0] * 10, 0) == [1.0] * 10, "an unstated width was not a no-op"
    try:
        trim_logits([1.0] * 8, 10)
    except SystemExit as error:
        assert "narrower reference" in str(error), error
    else:
        raise AssertionError("a row narrower than the port was accepted")

    for label, payload_variant, bias_variant, vocabulary in broken:
        assert contract_problems(
            payload_variant, bias_payload=bias_variant, vocabulary=vocabulary,
            visits=expected_visits, expected_layers=layers, core_layers=core_layers,
            passes=passes,
        ), f"the contract check accepted a broken dump: {label}"

    # And `--diagnostics-only` is the one way past the capture rule: it must
    # accept what the default refuses, or the partial mode is unusable; and it
    # must still refuse the things that are wrong rather than missing.
    for label, payload_variant, bias_variant, vocabulary in broken:
        partial = contract_problems(
            payload_variant, bias_payload=bias_variant, vocabulary=vocabulary,
            visits=expected_visits, expected_layers=layers, core_layers=core_layers,
            passes=passes, require_captures=False,
        )
        if "capture is missing" in " ".join(partial):
            raise AssertionError(f"diagnostics mode still refused a missing capture: {label}")
    for label, payload_variant, bias_variant, vocabulary in broken[1:6]:
        assert contract_problems(
            payload_variant, bias_payload=bias_variant, vocabulary=vocabulary,
            visits=expected_visits, expected_layers=layers, core_layers=core_layers,
            passes=passes, require_captures=False,
        ), f"diagnostics mode accepted a broken dump: {label}"
    # The non-finite arm is "wrong", not "missing", so the partial mode must
    # refuse it too -- a regression to `lambda values: []` would otherwise stay
    # green everywhere.
    label, payload_variant, bias_variant, vocabulary = broken[-1]
    assert contract_problems(
        payload_variant, bias_payload=bias_variant, vocabulary=vocabulary,
        visits=expected_visits, expected_layers=layers, core_layers=core_layers,
        passes=passes, require_captures=False,
    ), f"diagnostics mode accepted a broken dump: {label}"

    print(f"selftest: {len(capture.visits)} visit(s), {len(capture.messages)} message "
          f"entr(ies), {len(capture.bias)} bias row(s), {hidden}-wide, "
          f"{expected_visits} expected")
    print(f"selftest: bound layers at {found_label!r}, bias at one module per layer, "
          f"messages at {capture.bound['messages']!r}, "
          f"finalRead at {capture.bound['finalRead']!r}")
    print(f"selftest: rejected {len(capture.rejected)} candidate(s) by structure")
    try:
        dumped_keys, bias_keys = reader_keys()
    except LookupError as error:
        print(f"selftest: skipped the reader cross-check ({error})")
    else:
        missing = dumped_keys - PAYLOAD_KEYS
        assert not missing, (
            f"the reader indexes {sorted(missing)}, which this tool does not emit"
        )
        stale = PAYLOAD_KEYS - dumped_keys
        assert not stale, (
            f"this tool emits {sorted(stale)}, which the reader no longer indexes: "
            "the contract above is describing a dump nobody reads"
        )
        missing_bias = bias_keys - BIAS_KEYS
        assert not missing_bias, (
            f"the reader indexes {sorted(missing_bias)} from the bias dump, which this "
            "tool does not emit"
        )
        print(f"selftest: the reader cross-check agrees on {sorted(dumped_keys)} "
              f"and the bias dump's {sorted(bias_keys)}")

    print(f"selftest: the payload satisfies the gate's contract; {len(broken)} broken "
          "variants and every decoy were rejected, and diagnostics mode accepts only the "
          "ones whose defect is a MISSING capture")
    return 0


def main(argv):
    if "--selftest" in argv:
        return selftest()
    return run_reference([argument for argument in argv if argument != "--selftest"])


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
