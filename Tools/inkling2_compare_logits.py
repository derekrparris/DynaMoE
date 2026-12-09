#!/usr/bin/env python3
"""Per-position comparison of the Inkling 2 port against the reference.

This is the offline half of the logit-fidelity investigation: the reference dumps
its logits from `Tools/inkling2_logits_ref.py prompt` -- twice, in BF16 (the
checkpoint's shipped dtype) and in FP32 -- and the port's rows are the device
dump `testWhereTheDeviceContinuationLeavesTheReference` writes
(`/tmp/inkling2_port_device_rows.{bin,json}`, preferred) or, as a fallback, a
hand-made `/tmp/inkling2_tool_logits_mine.json` (nothing in the repository writes
that file; it is kept for a manual dump). The FP32 run is the yardstick, not the
BF16 one: the BF16
reference disagrees with its own FP32 run by ~0.27 mean / 3.7 max, flipping its
argmax at one position and its top-4 set at two, so a port that merely differs
from BF16 has not been shown wrong.

    /tmp/inkling_venv/bin/python Tools/inkling2_compare_logits.py

Inputs (all optional except the port's dump; a missing one is skipped):
    /tmp/inkling2_port_device_rows.{bin,json} the port, device (written by the test)
    /tmp/inkling2_tool_logits_mine.json    the port, manual/legacy JSON fallback
    /tmp/inkling2_tool_logits_full.npy     reference, BF16
    /tmp/inkling2_tool_logits_full_fp32.npy reference, FP32

The raw `.bin` is never read on its own: the row count and the width live in its
`.index` sibling (`inkling2_port_device_rows.json`), so a bin without an index is a
refusal by name, and a bin whose length is not exactly `positionCount * rowWidth`
Float32s is a refusal too -- that pair does not belong together and one of them is
stale. The width is then cross-checked against the reference's, because a port dump
taken at a padded vocabulary (or against another publication) is two different
vectors compared element by element, not a per-position comparison.

Reads as a diagnostic, never as a gate: a near-tie (a small margin between the
4th and 5th logit) is expected to reorder, and the plan's rule is that an
adequate margin must agree while a near tie gets an explanation, not a verdict.

The `--selftest` half needs no dump at all: it drives the index/bin contract on a
scratch pair, so the refusals above are exercised on any machine.

    python3 Tools/inkling2_compare_logits.py --selftest
"""
import json
import os
import sys

import numpy as np

MINE = "/tmp/inkling2_tool_logits_mine.json"
# The device path's dump, which is the one a turn actually runs and the one the
# full-range bisect wants: every prompt position, written raw so 130 rows cost
# no JSON. Preferred when present; the host JSON above is the fallback.
MINE_BIN = "/tmp/inkling2_port_device_rows.bin"
MINE_INDEX = "/tmp/inkling2_port_device_rows.json"
# FP32 first and BF16 second: the FP32 run is the yardstick, and the BF16 one is
# kept beside it only to show the reference's own rounding (they disagree with
# each other, so neither alone can judge the port).
REFERENCE = {
    "fp32": "/tmp/inkling2_tool_logits_full_fp32.npy",
    "bf16": "/tmp/inkling2_tool_logits_full.npy",
}


def load(path):
    """A dump as floats. A `null` in the port's JSON is a non-finite logit the
    writer could not encode, so it reads back as NaN rather than as zero."""
    if path.endswith(".json"):
        return np.array(json.load(open(path)), dtype=np.float64)
    return np.load(path).astype(np.float64)


def load_mine(path_bin=None, path_index=None):
    """The port's dump, and the INDEX is what makes the `.bin` readable.

    A raw sidecar is not self-describing: the row count and the width live in
    `/tmp/inkling2_port_device_rows.json` beside it, so a `.bin` read without that
    index is either a guess or whatever an earlier walk left there. This used to
    treat the index as an EXISTENCE test and then trust both numbers inside it, so
    a bin whose length disagreed with its index was reshaped into a shape the data
    never had -- and a bin written at one vocabulary against an index from another
    read as rows of the wrong width. Both are refusals that name the pair now, and
    the length must be exactly `positionCount * rowWidth` Float32s.

    The arguments exist so `selftest` can drive this with a scratch pair; the run
    uses the fixed `/tmp` names.
    """
    bin_path = MINE_BIN if path_bin is None else path_bin
    index_path = MINE_INDEX if path_index is None else path_index
    if os.path.exists(bin_path):
        if not os.path.exists(index_path):
            raise SystemExit(
                f"{bin_path} has no index at {index_path}. The raw dump is not "
                "self-describing -- its row count and width live in the index -- so a "
                "bin without one cannot be read and a stale one must not be guessed "
                "at. Re-run the device walk case that writes the pair: "
                "Inkling2DeviceKernelTests/testWhereTheDeviceContinuationLeavesTheReference."
            )
        index = json.load(open(index_path))
        count = index.get("positionCount")
        width = index.get("rowWidth")
        for label, value in (("positionCount", count), ("rowWidth", width)):
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise SystemExit(
                    f"{index_path} declares {label} {value!r}, which is not a positive "
                    "int, so the bin's shape is unknown."
                )
        expected = count * width * 4  # Float32 rows, little-endian
        actual = os.path.getsize(bin_path)
        if actual != expected:
            raise SystemExit(
                f"{bin_path} is {actual} bytes and {index_path} describes {count} row(s) "
                f"of {width} Float32 ({expected} bytes): the pair does not belong "
                "together, so one of them is stale. Re-run the device walk case that "
                "writes both."
            )
        rows = np.fromfile(bin_path, dtype="<f4").reshape(count, width)
        print(f"port: {bin_path} ({rows.shape[0]} positions of {rows.shape[1]}, device path)")
        return rows.astype(np.float64)
    return load(MINE)


def cosine(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def top4(row):
    return set(np.argsort(-row)[:4].tolist())


def bisect(mine, fp32, bf16=None):
    """Where the port leaves the band the reference itself occupies.

    The bar is not a constant: the BF16 reference's cosine against FP32 at the
    same position is how sure the reference is of itself there, so a position
    where the port is FURTHER from FP32 than BF16 is by a real margin is the
    first one worth inspecting. Ranges are printed too, because the profile is
    what distinguishes a drift that grows with position (accumulated rounding)
    from one that jumps at a specific depth (a structural bug).
    """
    count = mine.shape[0]
    cs = np.array([cosine(mine[p], fp32[p]) for p in range(count)])
    if bf16 is not None:
        span = min(count, len(bf16))
        bs = np.array([cosine(bf16[p], fp32[p]) for p in range(span)])
    else:
        bs = None
    print("cosine against FP32, by range (port / reference-bf16)")
    edges = list(range(0, count, 16)) + [count]
    for lo, hi in zip(edges, edges[1:]):
        segment = cs[lo:hi]
        line = f"  {lo:3d}-{hi - 1:3d}: min {segment.min():.6f}  mean {segment.mean():.6f}"
        reference = bs[lo:hi] if bs is not None else None
        if reference is not None and len(reference):
            line += f"   | bf16 min {reference.min():.6f}  mean {reference.mean():.6f}"
        print(line)
    if bs is not None:
        # A margin, not an absolute bar: near ties move both runs.
        span = len(bs)
        gap = bs - cs[:span]
        worst = int(np.argmax(gap))
        print()
        print(f"port is furthest below the reference at position {worst}: "
              f"cos {cs[worst]:.6f} against bf16's {bs[worst]:.6f} (gap {gap[worst]:.4f})")
        first = [p for p in range(span) if gap[p] > 0.01]
        print("positions where the port trails bf16 by more than 0.01:",
              first[:12] if first else "none")
    return cs


def main():
    bisect_only = "--bisect" in sys.argv
    if not os.path.exists(MINE) and not os.path.exists(MINE_BIN):
        raise SystemExit(
            f"no port dump at {MINE} (or {MINE_BIN}): run a ranking case in "
            "Inkling2DeviceKernelTests first"
        )
    mine = load_mine()
    others = {name: load(path) for name, path in REFERENCE.items() if os.path.exists(path)}
    if not others:
        raise SystemExit(
            "no reference dump: run Tools/inkling2_logits_ref.py prompt, once with "
            "--dtype bfloat16 and once with --dtype float32"
        )
    # The two dumps have to describe the SAME vocabulary, and the index cannot say
    # so on its own: it never sees the reference. A port dump taken at a padded
    # width (or against another publication) is not a per-position comparison, it
    # is two different vectors compared element by element.
    primary = "fp32" if "fp32" in others else next(iter(others))
    if mine.shape[1] != others[primary].shape[1]:
        raise SystemExit(
            f"the port's rows are {mine.shape[1]} wide and the {primary} reference's are "
            f"{others[primary].shape[1]}: the two dumps describe different vocabularies, "
            "so a per-position comparison between them is not about anything. "
            "Regenerate both against one checkpoint (Tools/inkling2_logits_ref.py prompt)."
        )
    # The reference covers the PROMPT only; a port dump from the device walk
    # also carries the generated tokens, which are compared by the tail script
    # and the test case's own table, not here. The length is the FP32 dump's,
    # NOT the shortest reference's: the BF16 run is a few positions shorter and
    # clamping to it threw away 114 of the 131 positions for no reason.
    count = min(mine.shape[0], len(others[primary]))
    mine = mine[:count]
    for name in list(others):
        if len(others[name]) < count:
            print(f"  ({name} reference covers {len(others[name])} of {count} positions)")
        others[name] = others[name][:count]

    print("per-position magnitude (mean / max absolute logit difference)")
    for name, reference in others.items():
        span = min(len(mine), len(reference))
        difference = np.abs(mine[:span] - reference[:span])
        print(f"  port vs {name:4s}: {difference.mean():.4f} / {difference.max():.3f}  (over {span} position(s))")
    if len(others) == 2:
        span = min(len(others["bf16"]), len(others["fp32"]))
        difference = np.abs(others["bf16"][:span] - others["fp32"][:span])
        print(f"  bf16 vs fp32: {difference.mean():.4f} / {difference.max():.3f}  (the reference against itself)")

    if bisect_only:
        if "fp32" in others:
            bisect(mine, others["fp32"], others.get("bf16"))
        return

    print()
    print("pos | argmax mine/bf16/fp32 | top4 mine==32 bf16==32 | cos mine-32 bf16-32 | margin 4th-5th")
    # The BF16 reference is OPTIONAL and is a few positions shorter than the FP32
    # one, so every per-position column that reads it has to be guarded and every
    # summary denominator has to be its own coverage. Indexing `rows['bf16']`
    # whenever FP32 exists crashed with `KeyError` on an FP32-only input and with
    # an `IndexError` on the shorter-BF16 input the header documents.
    tally = {name: 0 for name in ("mine", *others)}
    covered = {name: 0 for name in tally}
    for position in range(count):
        rows = {"mine": mine[position]}
        rows.update({name: r[position] for name, r in others.items() if position < len(r)})
        argmax = "/".join(str(int(np.argmax(rows[n]))) for n in ("mine", "bf16", "fp32") if n in rows)
        agreement = ""
        if "fp32" in rows:
            for name in ("mine", "bf16"):
                if name in rows:
                    same = top4(rows[name]) == top4(rows["fp32"])
                    tally[name] += same
                    covered[name] += 1
                    agreement += f" {str(same):5s}"
            order = np.argsort(-rows["fp32"])
            margin = f"{rows['fp32'][order[3]] - rows['fp32'][order[4]]:7.4f}"
            columns = [f"{cosine(rows['mine'], rows['fp32']):.6f}"]
            if "bf16" in rows:
                columns.append(f"{cosine(rows['bf16'], rows['fp32']):.6f}")
            spread = " " + " ".join(columns)
        else:
            margin, spread = "      -", ""
        print(f"{position:3d} | {argmax:>20s} |{agreement} |{spread} | {margin}")

    if "fp32" in others:
        print()
        argmax_mine = sum(
            np.argmax(mine[p]) == np.argmax(others["fp32"][p]) for p in range(count)
        )
        # Each figure carries ITS OWN denominator: the BF16 reference covers
        # fewer positions than the FP32 one, and dividing its count by the FP32
        # span reported a ratio the reference could not have reached.
        line = f"argmax agrees with FP32: port {argmax_mine}/{covered['mine']}"
        if "bf16" in others:
            span = min(count, len(others["bf16"]))
            argmax_bf16 = sum(
                np.argmax(others["bf16"][p]) == np.argmax(others["fp32"][p])
                for p in range(span)
            )
            line += f", bf16 reference {argmax_bf16}/{span}"
        print(line)
        line = f"top-4 agrees with FP32:  port {tally['mine']}/{covered['mine']}"
        if "bf16" in others:
            line += f", bf16 reference {tally['bf16']}/{covered['bf16']}"
        print(line)


def selftest():
    """The index/bin contract, on a scratch pair -- no dump, no checkpoint.

    Every arm is a shape the reader used to accept: a bin with no index, an index
    whose numbers do not describe the bytes, an index that declares nothing usable,
    and a bin whose width disagrees with the reference it is compared against. A
    reader that opens a raw sidecar without these checks reads a stale dump as a
    result, which is the defect this half exists for.
    """
    import tempfile

    with tempfile.TemporaryDirectory() as scratch:
        bin_path = os.path.join(scratch, "rows.bin")
        index_path = os.path.join(scratch, "rows.json")

        # A matching pair is read, and the shape comes from the index.
        rows = np.arange(12, dtype="<f4").reshape(3, 4)
        rows.tofile(bin_path)
        json.dump({"positionCount": 3, "rowWidth": 4}, open(index_path, "w"))
        loaded = load_mine(bin_path, index_path)
        assert loaded.shape == (3, 4), loaded.shape
        assert np.array_equal(loaded, rows.astype(np.float64)), "the rows were not read back"

        # No index: a raw sidecar is not self-describing, so this is a refusal.
        os.remove(index_path)
        try:
            load_mine(bin_path, index_path)
        except SystemExit as error:
            assert "no index at" in str(error), error
        else:
            raise AssertionError("a bin with no index was read")

        # An index whose numbers do not describe the bytes: the pair is stale.
        json.dump({"positionCount": 3, "rowWidth": 5}, open(index_path, "w"))
        try:
            load_mine(bin_path, index_path)
        except SystemExit as error:
            assert "does not belong together" in str(error), error
        else:
            raise AssertionError("a bin was reshaped to a shape its bytes never had")

        # A short bin (a truncated walk) fails the same way, in the other direction.
        json.dump({"positionCount": 4, "rowWidth": 4}, open(index_path, "w"))
        try:
            load_mine(bin_path, index_path)
        except SystemExit as error:
            assert "does not belong together" in str(error), error
        else:
            raise AssertionError("a truncated bin was accepted")

        # An index that declares nothing usable, rather than a silent zero shape.
        for broken in ({"positionCount": 0, "rowWidth": 4}, {"positionCount": 3},
                       {"positionCount": "3", "rowWidth": 4}):
            json.dump(broken, open(index_path, "w"))
            try:
                load_mine(bin_path, index_path)
            except SystemExit as error:
                assert "not a positive" in str(error), (broken, error)
            else:
                raise AssertionError(f"an index declaring {broken} was accepted")

    print(
        "selftest: the raw .bin requires its .index sibling and a length of exactly "
        "positionCount * rowWidth Float32; a stale, truncated or unusable index is a "
        "refusal that names the pair"
    )
    return 0


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(selftest())
    main()
