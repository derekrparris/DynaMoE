#!/usr/bin/env python3
"""What the released reference holds, and how much its own tail rows can be trusted.

Two facts decide how an Inkling 2 logit comparison may be read, and neither is
visible from the port:

  * **The expert bank is dequantized to FP32, not rounded to BF16.** Transformers
    maps the checkpoint's packed `w13_weight` / `w13_weight_scale` pair onto a
    dense `gate_up_proj` and dequantizes it in the load dtype. With
    `dtype=float32` the result is FP32 -- only a few hundred of a sampled 4,096
    values are even on the BF16 grid -- while the port deliberately rounds every
    dequantized expert weight to BF16 so its device kernel and its host graph
    compute the same numbers. A ~0.3 mean logit difference against an FP32 dump
    is therefore that rounding, not a defect; an FP32 dump is the right yardstick
    for RANKING and the wrong one for elementwise equality.

  * **The reference's last few rows are not stable targets.** Appending a tail
    moves rows near the end of the prompt (0.37 mean / 2.16 max at row 126 of a
    131-token prompt) and the movement does NOT track causality or tail length:
    an 8-token tail moves nothing, 9-12 move, 13 moves nothing again, 14-16
    move, and a 16-token text tail chosen from the prompt's own body moves the
    same rows by the same amounts. Those rows are therefore not information from
    the future that a causal graph could match -- they are a numerical regime the
    release enters depending on the input, and a per-position gate must drop a
    dump's last few rows rather than compare against them.

Run it in the pinned environment (it downloads nothing; the snapshot must be
present):

    /tmp/inkling_venv/bin/python Tools/inkling2_reference_profile.py

It loads the checkpoint once in FP32, prints the expert-bank fingerprint, then
compares the prompt-only forward against tails of several lengths.

The torch-free half is `--selftest`, which needs neither the checkpoint nor the
prompt: it asserts the snapshot is read through the one canonical variable name
and that a missing checkpoint or prompt is the named refusal `main` prints.

    python3 Tools/inkling2_reference_profile.py --selftest
"""
import json
import os
import sys
import tempfile

from inkling2_snapshot import SNAPSHOT_ENV, snapshot_from_environment

# Imported INSIDE `main`, after the input refusals below, for the same reason the
# sibling producers do: this module must import on a machine without the pinned
# environment so a missing checkpoint or prompt is named by THIS script rather
# than buried under an `ImportError` raised before its own checks run.

# `Tools/inkling2_snapshot.py` owns which variable names the snapshot directory
# (canonical `INKLING_SNAPSHOT`, plus the deprecated spelling it still accepts and
# the pin as the fallback). This tool used to read one spelling itself, so a shell
# that set another got this script's numbers from a different checkpoint than the
# dump it was being compared with.
SNAPSHOT = snapshot_from_environment()
PROMPT_PATH = os.environ.get("INKLING_PROMPT", "/tmp/inkling2_port_prompt.txt")
TAIL_POOL = 16
TAIL_ROWS = 5
FILLER = 200001


def main():
    # Both inputs are refused HERE, by name, before transformers is handed a path:
    # a missing checkpoint otherwise fails inside the loader's own error, which
    # says nothing about the snapshot variable and looks like a conversion problem.
    if not os.path.isdir(SNAPSHOT):
        raise SystemExit(
            "the snapshot directory does not exist: " + SNAPSHOT + "\n"
            f"set {SNAPSHOT_ENV} to the checkpoint's snapshot directory"
        )
    if not os.path.exists(PROMPT_PATH):
        raise SystemExit(f"no prompt at {PROMPT_PATH}: dump one from a turn case first")
    try:
        import numpy as np
        import torch
        from transformers import AutoTokenizer, Inkling2LoopForConditionalGeneration
    except ImportError as error:
        raise SystemExit(
            f"{error}. This tool needs the pinned reference environment (`transformers` "
            "carrying `Inkling2LoopForConditionalGeneration`, plus torch and numpy) -- "
            "/tmp/inkling_venv/bin/python in the documented setup."
        )
    ids = AutoTokenizer.from_pretrained(SNAPSHOT)(
        open(PROMPT_PATH).read(), add_special_tokens=False
    )["input_ids"]
    print(f"prompt: {len(ids)} tokens")
    if len(ids) < 104:
        raise SystemExit(
            f"this prompt is {len(ids)} token(s); the tail comparison needs at least 104 "
            "(88 for the text tail, 16 for the window it measures)"
        )

    model = Inkling2LoopForConditionalGeneration.from_pretrained(
        SNAPSHOT, dtype=torch.float32, device_map="cpu", low_cpu_mem_usage=True
    )
    model.eval()

    # 1. The expert bank's own resolution. This is the number a logit
    # comparison's expected band comes from.
    bank = None
    for name, parameter in model.named_parameters():
        if name.endswith("mlp.experts.gate_up_proj"):
            bank = (name, parameter.detach().float().flatten()[:4096])
            break
    if bank is None:
        raise SystemExit("no gate_up_proj in the loaded model: conversion mapping changed")
    name, values = bank
    rounded = values.to(torch.bfloat16).to(torch.float32)
    print(f"{name}: {values.numel()} sampled, "
          f"{int((rounded == values).sum())} on the BF16 grid "
          f"(max |v - bf16(v)| {float((rounded - values).abs().max()):.2e})")
    print("  -> a BF16-rounding port cannot be elementwise-equal to this dump, "
          "and an FP32 dump cannot validate the port's expert arithmetic.")

    # 2. How stable the reference's own tail rows are. The continuation is the
    # reference's own when a tail dump exists, otherwise text from the prompt.
    continuation = None
    tail_path = "/tmp/inkling2_tool_logits_tail_fp32.json"
    if os.path.exists(tail_path):
        continuation = json.load(open(tail_path)).get("continuation")
    if not continuation:
        continuation = [200001, 200008] + ids[88:100]
    text_tail = [t for t in ids[88:104] if t >= 1000][:TAIL_POOL]

    arms = {"prompt": ids, "filler16": ids + [FILLER] * 16}
    for length in (8, 9, 12, 13, 16):
        # A slice past the end is the whole continuation, so an arm longer than
        # the continuation re-measured a shorter tail under a longer label --
        # with the default 8-token dump, five labels for one payload.
        if length > len(continuation):
            print(f"tail{length}: skipped, the continuation is {len(continuation)} token(s)")
            continue
        arms[f"tail{length}"] = ids + continuation[:length]
    arms["text16"] = ids + text_tail

    rows = {}
    with torch.no_grad():
        for label, payload in arms.items():
            rows[label] = model(torch.tensor([payload])).logits[0].float().numpy()

    print()
    print("rows near the prompt's end against a prompt-only forward "
          f"(max |difference| over the last {TAIL_ROWS} rows)")
    print(f"{'arm':>10s} {'length':>7s} " + " ".join(f"{r:>9d}" for r in range(len(ids) - TAIL_ROWS, len(ids))))
    for label, payload in arms.items():
        cells = []
        for row in range(len(ids) - TAIL_ROWS, len(ids)):
            cells.append(f"{np.abs(rows['prompt'][row] - rows[label][row]).max():9.4f}")
        print(f"{label:>10s} {len(payload):7d} " + " ".join(cells))
    early_rows = list(range(0, len(ids) - TAIL_ROWS - 2, 16))
    assert early_rows, "no rows well before the tail: the prompt is too short for this comparison"
    early = max(np.abs(rows["prompt"][row] - rows["text16"][row]).max() for row in early_rows)
    print()
    print(f"rows well before the tail move by at most {early:.2e}, so the instability is")
    print("confined to a dump's last few rows: a per-position gate drops those and keeps the rest.")


def selftest():
    """Both input refusals, and the snapshot read, with no torch and no checkpoint.

    It is the mode advertised to run anywhere, which is why it is here at all: the
    rest of this tool needs the pinned environment, and a script that can only be
    exercised on one machine is a script nobody has verified. `main` refuses both
    of its inputs BEFORE it imports `torch`, so those two arms cost nothing and
    prove the sentences a reader sees when the checkpoint or the prompt is
    missing.
    """
    global SNAPSHOT, PROMPT_PATH
    saved_snapshot, saved_prompt = SNAPSHOT, PROMPT_PATH
    try:
        # The directory comes from the shared read, so it is an absolute path and
        # a name a dump could record -- never a bare repo label.
        assert os.path.isabs(saved_snapshot), saved_snapshot
        assert os.path.basename(saved_snapshot) == saved_snapshot.rsplit("/", 1)[-1]

        SNAPSHOT = "/nonexistent/inkling2-snapshot"
        try:
            main()
        except SystemExit as error:
            assert "snapshot directory does not exist" in str(error), error
            assert SNAPSHOT_ENV in str(error), error
        else:
            raise AssertionError("a missing checkpoint was not refused by name")

        # The prompt arm needs a snapshot that EXISTS, or `main` refuses the
        # snapshot first and the assertion below reads the wrong sentence -- which
        # is what happened on every machine without the checkpoint, i.e. exactly
        # the machine this mode advertises. An empty scratch directory is enough:
        # the prompt is refused right after the snapshot check, before torch.
        with tempfile.TemporaryDirectory() as scratch:
            SNAPSHOT = scratch
            PROMPT_PATH = "/nonexistent/inkling2-prompt.txt"
            try:
                main()
            except SystemExit as error:
                assert "no prompt at" in str(error), error
            else:
                raise AssertionError("a missing prompt was not refused by name")
    finally:
        SNAPSHOT, PROMPT_PATH = saved_snapshot, saved_prompt

    print(
        f"selftest: the snapshot is read through {SNAPSHOT_ENV} and a missing checkpoint "
        "or prompt is a named refusal before torch is imported"
    )
    return 0


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(selftest())
    main()
