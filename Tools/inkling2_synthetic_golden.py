#!/usr/bin/env python3
"""Dump reference goldens for the synthetic Inkling 2 checkpoint.

Runs the PINNED Transformers implementation over the fixture that
`inkling2_synthetic.py` writes and records, for the last prompt position:

  * every decoder layer VISIT's output (48 entries for the published schedule,
    24 for the fixture's 12 layers with a 6-layer core),
  * the post-attention convolution of each visit,
  * the final logits.

It does NOT record the block stack's final read (`attnResOutputQuery`). That
vector is captured by the PUBLISHED-checkpoint producer, `inkling2_goldens.py`,
and compared by `Inkling2HostForwardTests`, which requires it. This dump never
carried a `finalRead` key at all, while the fixture's Swift case guarded a
comparison on one -- so that branch could never run on any machine. The fixture case now asserts
only what this dump can support (that the host emitted a final read, at the
model's width), and the reference comparison stays where a reference exists.

`visitLayers` was emitted and read by nothing -- the visit list IS call order --
so it is gone rather than maintained for a reader that does not exist.

The per-visit captures come from forward hooks on the layer modules, so they are
the reference's own arithmetic rather than a second written model.

A REFUSED RUN IS A FAILED RUN, and it writes a `.refused` name. This producer used
to write `/tmp/inkling2_synth_goldens.json` and exit 0 whatever the capture held: a
reference whose hooks never fired -- a renamed module, an empty `layers` stack, a
forward that answered nothing -- produced a dump with no visits and no
post-attention rows under the name the fixture's two Swift cases read, so a count
assertion in one was the only symptom and the other compared nothing. The reference
data is the fixture this tool is pointed at, so it is REFUSED by name when that is
missing (no directory, no `config.json`) or unverifiable (a capture whose visit and
post-attention counts disagree, a row that is not the same width as its neighbours,
empty ids, empty or non-finite logits). The numbers are still written -- under
`<out>.refused.json`, with the canonical name cleared -- because the numbers are the
expensive part and a partial artifact left where a gate reads it makes that gate
assert nothing while still reading verified. `--diagnostics-only` is the explicit
way to keep the canonical name on purpose.

The two arguments are PARSED, not taken from `sys.argv` raw: `[fixture]` and `[out]`
used to be read positionally, so a flag became a fixture directory, a relative path
resolved against whatever directory the caller happened to be in, and a
file/directory mix-up failed inside `open()` naming neither the argument nor the
tool. Both are resolved against the caller's cwd and refused by name when their
shape is wrong.

    /tmp/inkling_venv/bin/python Tools/inkling2_synthetic_golden.py
    /tmp/inkling_venv/bin/python Tools/inkling2_synthetic_golden.py \\
        /tmp/inkling2_synth /tmp/inkling2_synth_goldens.json

The torch-free half is `--selftest`, which needs neither the reference environment
nor a checkpoint: it drives the argument refusals and the capture contract,
including the empty capture that used to be written as a golden.

    python3 Tools/inkling2_synthetic_golden.py --selftest
"""
import argparse
import json
import math
import os
import sys

FIXTURE = "/tmp/inkling2_synth"
OUT = "/tmp/inkling2_synth_goldens.json"
IDS = [1, 2, 3, 4, 5, 6, 7, 8]


def refused_name(path):
    """`.../x.json` -> `.../x.refused.json`: where a refused run writes instead.

    The rule both sibling producers follow (`inkling2_goldens.py`,
    `inkling2_logits_ref.py`): a dump left under the gate's own name is worse than
    none, because the gate then reports a numeric mismatch that names the
    arithmetic when its own producer called the dump non-conforming. Keeping the
    extension keeps the refused artifact identifiable.
    """
    stem, extension = os.path.splitext(path)
    return stem + ".refused" + extension


def parse_arguments(argv):
    """`[fixture] [out]`, resolved and shape-checked by NAME.

    Both used to be `sys.argv[1]` / `sys.argv[2]` with defaults, which is not a
    path: the fixture's own sibling (`inkling2_synthetic.py`) documents the same
    trap, where a mistyped option became a directory to write a checkpoint into.
    """
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "fixture", nargs="?", default=FIXTURE,
        help="the synthetic checkpoint directory to run (default: %(default)s)",
    )
    parser.add_argument(
        "out", nargs="?", default=OUT,
        help="where to write the goldens (default: %(default)s)",
    )
    args = parser.parse_args(argv)

    fixture = os.path.abspath(os.path.expanduser(args.fixture))
    if os.path.isfile(fixture):
        raise SystemExit(
            f"the fixture is a file ({fixture}); it names the DIRECTORY "
            "`Tools/inkling2_synthetic.py` wrote."
        )
    if not os.path.isdir(fixture):
        raise SystemExit(
            f"no fixture at {fixture}: run `python3 Tools/inkling2_synthetic.py "
            f"{args.fixture}` first. A synthetic golden is worthless without the "
            "checkpoint it describes, so this is a refusal rather than an empty dump."
        )
    if not os.path.isfile(os.path.join(fixture, "config.json")):
        raise SystemExit(
            f"{fixture} holds no config.json, so it is not a checkpoint: re-run "
            "`Tools/inkling2_synthetic.py` into it."
        )

    out = os.path.abspath(os.path.expanduser(args.out))
    if os.path.isdir(out):
        raise SystemExit(f"the output path is a directory ({out}); it names a FILE to write.")
    parent = os.path.dirname(out)
    if parent and not os.path.isdir(parent):
        raise SystemExit(
            f"the output path is {out}, whose directory {parent} does not exist; create "
            "it first so a refused run cannot land somewhere unexpected."
        )
    return fixture, out


def capture(fixture):
    """The reference's own numbers for the fixture's eight-token prompt.

    The imports are HERE rather than at module scope for the reason the sibling
    producers defer theirs: the argument refusals above have to be reachable on a
    machine without the pinned environment, and an `ImportError` raised while this
    file is still being imported is a traceback in a place no reader looks.
    """
    try:
        import torch
        from transformers import Inkling2LoopForConditionalGeneration
    except ImportError as error:
        raise SystemExit(
            f"{error}. This half needs the pinned reference environment "
            "(`transformers` carrying `Inkling2LoopForConditionalGeneration`, plus "
            "torch) -- /tmp/inkling_venv/bin/python in the documented setup."
        )

    model = Inkling2LoopForConditionalGeneration.from_pretrained(
        fixture, dtype=torch.float32, device_map="cpu", low_cpu_mem_usage=True
    )
    model.eval()
    text = model.model.language_model

    visits, post_attention = [], []
    for i, layer in enumerate(text.layers):
        def hook(module, args, kwargs, output, idx=i):
            hidden = output[0] if isinstance(output, tuple) else output
            visits.append({"physicalLayer": idx, "output": hidden.detach().float()[-1, -1].tolist()})
        layer.register_forward_hook(hook, with_kwargs=True)
        def conv_hook(module, args, kwargs, output, idx=i):
            value = output[0] if isinstance(output, tuple) else output
            post_attention.append({"physicalLayer": idx, "output": value.detach().float()[-1, -1].tolist()})
        layer.post_attention_convolution.register_forward_hook(conv_hook, with_kwargs=True)

    with torch.no_grad():
        out = model(torch.tensor([IDS]))

    # The checkpoint PADS its unembedding (`vocab_size` 128 against
    # `unpadded_vocab_size` 120) and the port returns only the unpadded rows, so
    # the reference's padded tail is not this model's output. Keeping it made
    # every comparison fail on width alone (`rel()` answers infinity when the
    # counts differ), i.e. the golden could never pass once it was regenerated.
    logits = out.logits[0, -1].float()
    text_config = getattr(model.config, "text_config", model.config)
    unpadded = getattr(text_config, "unpadded_vocab_size", None)
    if isinstance(unpadded, int) and 0 < unpadded <= logits.numel():
        logits = logits[:unpadded]
    return {
        "ids": list(IDS),
        "visits": [entry["output"] for entry in visits],
        "postAttention": [entry["output"] for entry in post_attention],
        "logits": logits.tolist(),
    }


def payload_problems(payload):
    """What the capture must hold to be a golden at all.

    Each arm is a way this dump could be written with nothing a reader can use. The
    visit and post-attention lists come from two separate hooks on the same
    modules, so their counts are an independent check on each other, and a visit
    whose row is a different width from its neighbour is not one model's forward.
    """
    problems = []
    ids = payload.get("ids")
    if not isinstance(ids, list) or not ids or not all(isinstance(i, int) for i in ids):
        problems.append("ids must be a non-empty list of ints")

    visits = payload.get("visits")
    if not isinstance(visits, list) or not visits:
        # The fail-open this producer shipped: no hook fired, and the dump was
        # still written under the name the fixture's cases read.
        problems.append("the reference captured no visit, so this dump describes no forward")
        visits = []
    post = payload.get("postAttention")
    if not isinstance(post, list) or not post:
        problems.append("the reference captured no post-attention convolution")
        post = []
    if visits and post and len(post) != len(visits):
        problems.append(
            f"postAttention holds {len(post)} row(s) against {len(visits)} visit(s): one "
            "hook fired and the other did not"
        )
    for label, rows in (("visit", visits), ("postAttention", post)):
        widths = {len(row) for row in rows if isinstance(row, list)}
        if rows and (not widths or len(widths) != 1):
            problems.append(f"the {label} rows are not all one width: {sorted(widths)}")
        if any(
            not isinstance(row, list) or not row
            or not all(isinstance(value, (int, float)) and not isinstance(value, bool)
                       and math.isfinite(value) for value in row)
            for row in rows
        ):
            problems.append(f"a {label} row is empty or carries a non-finite value")

    logits = payload.get("logits")
    if not isinstance(logits, list) or not logits:
        problems.append("logits must be a non-empty list")
    elif not all(
        isinstance(value, (int, float)) and not isinstance(value, bool)
        and math.isfinite(value) for value in logits
    ):
        problems.append("logits carries a non-finite value, so no token can be ranked")
    return problems


def report(problems, out_path, diagnostics_only=False):
    """Say what is wrong and answer the exit code, the way the siblings do."""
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
        f"REFUSING: writing the numbers to {refused_name(out_path)} so they are kept "
        "without a gate reading them, and clearing the canonical name. Re-run with "
        "--diagnostics-only to accept a partial artifact on purpose."
    )
    return 1


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    diagnostics_only = "--diagnostics-only" in argv
    fixture, out_path = parse_arguments(
        [argument for argument in argv if argument != "--diagnostics-only"]
    )
    payload = capture(fixture)
    problems = payload_problems(payload)
    status = report(problems, out_path, diagnostics_only=diagnostics_only)
    written = refused_name(out_path) if status else out_path
    with open(written, "w") as handle:
        json.dump(payload, handle)
    if status:
        # The canonical name is cleared: another run's numbers under the name this
        # run's gates read is how a refused dump became a numeric mismatch that
        # named the arithmetic instead of the missing capture.
        try:
            os.remove(out_path)
        except OSError:
            pass
    print(
        "wrote", written, "visits", len(payload["visits"]),
        "postAttention", len(payload["postAttention"]),
        "logits", len(payload["logits"]),
    )
    return status


def selftest():
    """The refusals, the `.refused` name and the capture contract -- no torch.

    The capture itself needs the reference environment, but every arm that decides
    whether a dump may carry the gate's name does not, and those arms are what this
    producer got wrong: it wrote the canonical file whatever it had captured.
    """
    import tempfile

    with tempfile.TemporaryDirectory() as scratch:
        # A missing fixture is a refusal that names the producer to run -- not a
        # traceback from inside a loader, and not an empty golden.
        try:
            parse_arguments([os.path.join(scratch, "absent")])
        except SystemExit as error:
            assert "no fixture at" in str(error), error
            assert "inkling2_synthetic.py" in str(error), error
        else:
            raise AssertionError("a missing fixture was accepted")

        # A file where a directory belongs.
        stray = os.path.join(scratch, "not-a-fixture")
        with open(stray, "w") as handle:
            handle.write("{}")
        try:
            parse_arguments([stray])
        except SystemExit as error:
            assert "is a file" in str(error), error
        else:
            raise AssertionError("a file was accepted as the fixture directory")

        # A directory that is not a checkpoint.
        fixture = os.path.join(scratch, "fixture")
        os.makedirs(fixture)
        try:
            parse_arguments([fixture])
        except SystemExit as error:
            assert "no config.json" in str(error), error
        else:
            raise AssertionError("a directory without config.json was accepted")
        with open(os.path.join(fixture, "config.json"), "w") as handle:
            handle.write("{}")

        # The output path: resolved, and a wrong shape refused by name.
        out = os.path.join(scratch, "goldens.json")
        assert parse_arguments([fixture, out]) == (fixture, out)
        try:
            parse_arguments([fixture, fixture])
        except SystemExit as error:
            assert "is a directory" in str(error), error
        else:
            raise AssertionError("a directory was accepted as the output file")
        try:
            parse_arguments([fixture, os.path.join(scratch, "absent", "out.json")])
        except SystemExit as error:
            assert "does not exist" in str(error), error
        else:
            raise AssertionError("an output path with a missing parent was accepted")
        # argparse, so a flag is a flag rather than a fixture directory. Its usage
        # line goes to stderr and is swallowed here, so this selftest reads as its
        # own output.
        import contextlib
        import io

        try:
            with contextlib.redirect_stderr(io.StringIO()):
                parse_arguments(["--nonsense"])
        except SystemExit as error:
            assert error.code != 0, "an unknown option was accepted"
        else:
            raise AssertionError("an unknown option was accepted as a fixture")

        # The refusal contract: a capture with nothing in it is a FAILED run, and
        # it writes a name no gate reads.
        empty = {"ids": [1], "visits": [], "postAttention": [], "logits": [0.5]}
        problems = payload_problems(empty)
        assert problems, "an empty capture satisfied the contract"
        assert any("no visit" in problem for problem in problems), problems
        assert any("post-attention" in problem for problem in problems), problems
        assert report(problems, out) == 1, "a refused capture exited 0"
        assert refused_name(out) == os.path.join(scratch, "goldens.refused.json")
        assert report(problems, out, diagnostics_only=True) == 0, (
            "--diagnostics-only did not accept the partial artifact it exists for"
        )

        # A complete capture passes, so the check is not simply always red.
        good = {
            "ids": list(IDS),
            "visits": [[0.5, -1.0], [0.25, 0.75]],
            "postAttention": [[0.5, -1.0], [0.25, 0.75]],
            "logits": [0.0, 1.0, -2.0],
        }
        assert not payload_problems(good), "; ".join(payload_problems(good))
        assert report([], out) == 0

        # Each arm must be able to fire on its own, or the contract is decoration:
        # a count mismatch between the two hooks, a ragged width, a non-finite
        # logit, no logits at all, and no ids.
        for label, variant in (
            ("a count mismatch", {**good, "postAttention": good["postAttention"][:1]}),
            ("a ragged width", {**good, "visits": good["visits"] + [[0.5]]}),
            ("a non-finite logit", {**good, "logits": [float("nan")]}),
            ("no logits", {**good, "logits": []}),
            ("no ids", {**good, "ids": []}),
        ):
            assert payload_problems(variant), f"the contract accepted {label}"

    print(
        "selftest: a missing or malformed fixture, a directory as the output path and an "
        "output path with no parent are each refused by name; an empty capture exits 1 "
        "and writes a `.refused` name; and a complete capture is accepted"
    )
    return 0


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(selftest())
    sys.exit(main())
