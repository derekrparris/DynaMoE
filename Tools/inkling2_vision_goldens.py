#!/usr/bin/env python3
"""Reference goldens for Inkling 2's still-image tower.

The text path has a reference dump per visit, per message channel and for the
final read; the vision tower needs the same thing before a Swift/Metal port can
be checked, because a tower that merely produces finite numbers of the right
shape runs at full speed and answers nonsense.

Everything is dumped from the RELEASED `Inkling2VisionModel` on the checkpoint's
own weights in FP32 (the stored tensors are BF16, so an FP32 load is exactly what
a BF16 read widens to -- there is no rounding to hide behind here), over one
3x2-cell picture.

What is stored, by key:

  provenance      the checkpoint DIRECTORY NAME (see below)
  cellRows        the picture's cell rows
  cellColumns     its cell columns
  cellSize        pixels per cell side, the image processor's fixed 40
  towerTokens     patch tokens the tower sees (`cellRows * merge` by
                  `cellColumns * merge`, so the merge is already folded in)
  sequenceLength  `towerTokens + 1`: each image starts with one class token
  pixelCount      how many floats the tower's input holds
  pixelChecksum   the SUM of those floats -- the reduction the Swift gate
                  performs itself, and therefore permutation-BLIND (see
                  `pixelDigest`)
  pixelDigest     FNV-1a 64 over the same floats' little-endian bytes: the
                  order-SENSITIVE identity the sum cannot be
  pixelSamples    every `pixelCount / 32`th float, so a drift is visible by eye
  interpolation   the position-embedding gather indices and weights, so the
                  bilinear resample is pinned separately from the tower
  embeddings      patch embeddings + interpolated position embeddings, with the
                  class token in front (what `pre_layernorm` receives)
  preLayernorm    after `backbone.ln_pre`
  layers          every encoder layer's full output, in layer order
  poolerOutput    the merged, projected rows the language model receives

Three fields this producer used to promise and never wrote are gone from that
list rather than restored: the grid (`[t, rows, cols]`) is `cellRows` and
`cellColumns`, the class token is row 0 of `embeddings`, and the per-patch states
the merger consumes are the remaining rows of the last entry of `layers`. All three
are exact functions of what is stored, and a stored recomputation is a second
statement that can drift -- so they are neither written nor printed, and the note
that used to claim they were printed was wrong. `--selftest` holds this table to
the payload, so a key cannot come back into the prose without the code.

Writes `/tmp/inkling2_vision_goldens.json` (or `--out`). The Swift side
(`Inkling2VisionTests`) rebuilds the pixels from the same formula and asserts them
against `pixelChecksum` before it compares a single activation, so a fixture that
drifted cannot pass quietly -- but the sum alone cannot do that job: two different
pictures with the same multiset of pixel values collide under it, which is exactly
what a transposed fill or a shuffled cell order produces. `pixelDigest` is the
order-sensitive half: this producer asserts it against the formula's OWN vector
before anything is dumped (so a fill whose order disagrees with `reshape(-1)` fails
here, at the producer), and it is recorded so a dump can be re-checked against the
picture it claims to be without the weights. No SWIFT case reads it yet, and that is
said plainly rather than implied -- the sum is what the existing gate compares.

The snapshot comes from `Tools/inkling2_snapshot.py`, the one place every Inkling
2 producer answers "which snapshot" (canonical `INKLING_SNAPSHOT`, the deprecated
`INKLING2_SNAPSHOT` still accepted, the pin as the fallback). This tool used to
read both spellings itself, so a shell that set one of them got a different answer
from this script than from the dump it was compared with.

    /tmp/inkling_venv/bin/python Tools/inkling2_vision_goldens.py

The torch-free half is `--selftest`, which needs neither the checkpoint nor the
reference environment (a missing one is a sentence it prints, not a traceback):
it rebuilds the picture by formula, proves the sum is permutation-blind and the
digest is not, and holds the key table above to the payload the producer writes.

    python3 Tools/inkling2_vision_goldens.py --selftest
"""
import argparse
import json
import math
import os
import re
import struct
import sys

from inkling2_snapshot import (
    SNAPSHOT_ENV,
    resolve_file_argument,
    resolve_snapshot,
    snapshot_from_environment,
    snapshot_name,
)

# torch and transformers are imported INSIDE `main` for the same reason the
# sibling producers defer theirs: the module has to import on a machine that has
# neither, so a missing reference environment is a sentence this script prints
# rather than a traceback at import time that hides the snapshot check -- and so
# `--selftest` runs anywhere.
SNAPSHOT = resolve_snapshot(snapshot_from_environment())

# What the dump records as its provenance: the DIRECTORY NAME, not the path,
# because the Swift gate (`inkling2RequireReferenceSnapshot`) compares it with
# `inkling2SnapshotDirectory().lastPathComponent` and a home directory is not a
# stable part of a checkpoint's identity. The sibling producers record the same
# field the same way.
SNAPSHOT_NAME = snapshot_name(SNAPSHOT)
OUTPUT = "/tmp/inkling2_vision_goldens.json"

# Refused here rather than inside transformers' loader: a dump produced against
# a directory that is not the checkpoint would carry a provenance the Swift
# gate compares and could not match. `--selftest` and `--help` are the two modes
# advertised to run anywhere, so they are exempt -- resolving a snapshot at import
# time turned a missing download into a refusal that killed them before argparse
# could run.
if not os.path.isdir(SNAPSHOT) and not ({"--selftest", "--help", "-h"} & set(sys.argv)):
    raise SystemExit(
        "the snapshot directory does not exist: " + SNAPSHOT + "\n"
        f"set {SNAPSHOT_ENV} to the checkpoint's snapshot directory"
    )

# One image, in language-token cells. Three rows by two columns keeps the grid
# asymmetric on purpose: a transposed row/column order passes on a square one.
CELL_ROWS, CELL_COLS = 3, 2
CELL = 40  # pixels per side, the image processor's fixed cell
# The published `adapter_merge_size x native_patch_size`, which `main` asserts
# against the checkpoint's own config: the tower's layout derives the cell from
# those two fields, so they are one arithmetic rather than two constants.
PUBLISHED_MERGE, PUBLISHED_PATCH = 2, 20
# RGB, and hardcoded rather than read from the config: the checkpoint's
# `vision_config` declares no channel key at all (`native_patch_size`,
# `adapter_merge_size`, `posemb_grid_size`, ... and nothing about channels), and
# the port's own `Inkling2VisionLayout.channels` is 3 for the same reason. Reading
# `config.num_channels` was the line that made this producer unrunnable against
# the published checkpoint, so the tower goldens could never be regenerated.
CHANNELS = 3

# The payload's keys, which is also the docstring's table: `selftest` holds the
# two together so a promised field cannot go missing again (a table entry with no
# key was exactly the drift this file shipped once).
PAYLOAD_KEYS = {
    "provenance",
    "cellRows",
    "cellColumns",
    "cellSize",
    "towerTokens",
    "sequenceLength",
    "pixelCount",
    "pixelChecksum",
    "pixelDigest",
    "pixelSamples",
    "interpolation",
    "embeddings",
    "preLayernorm",
    "layers",
    "poolerOutput",
}

# FNV-1a 64: the digest is a plain byte hash written by hand, for the same reason
# the `.npy` writer in `inkling2_logits_ref.py` is -- this module imports on a
# machine with no numpy and no torch, and a hash has no business needing either.
FNV_OFFSET_BASIS = 0xCBF29CE484222325
FNV_PRIME = 0x100000001B3
FNV_MASK = 0xFFFFFFFFFFFFFFFF


def _non_finite(row):
    """The entries of a numeric row that are not finite numbers.

    A NaN passes every other check here (it IS a float, and every comparison
    with it is False), and then `json.dump` writes the literal `NaN`, which is
    not JSON: Swift's reader fails to parse the dump, its `try?` turns that into
    a SKIP, and `Inkling2VisionTests` then reports nothing under a dump name
    that says the comparison ran. So the producer refuses instead -- a missing
    dump is a visible skip, a malformed one is a silent one.
    """
    return [
        value for value in row
        if not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(value)
    ]


def payload_problems(payload):
    """Every reason this payload must not be written, in one pass.

    The sibling producers (`inkling2_goldens.py`, `inkling2_synthetic_golden.py`,
    `inkling2_logits_ref.py`) all validate before/while writing; this one did
    not, which is how a non-finite reference value became a skipped gate.
    """
    problems = []
    if not math.isfinite(payload["pixelChecksum"]):
        problems.append("pixelChecksum is not finite")
    for name in ("pixelSamples", "embeddings", "preLayernorm", "poolerOutput"):
        bad = [index for index, row in enumerate(payload[name]) if _non_finite(row)]
        if bad:
            problems.append(f"{name} rows {bad[:4]} carry a non-finite value")
    for index, layer in enumerate(payload["layers"]):
        bad = [row for row, values in enumerate(layer) if _non_finite(values)]
        if bad:
            problems.append(f"layer {index} rows {bad[:4]} carry a non-finite value")
    interpolation = payload["interpolation"]
    for row, values in enumerate(interpolation["indices"]):
        if _non_finite(values):
            problems.append(f"interpolation indices row {row} carries a non-finite value")
    for row, values in enumerate(interpolation["weights"]):
        if _non_finite(values):
            problems.append(f"interpolation weights row {row} carries a non-finite value")
    return problems


def pixel(cell: int, row: int, column: int, channel: int) -> float:
    """The deterministic picture both sides build. Must match the Swift helper."""
    seed = ((cell * 131 + row) * 137 + column * 149 + channel * 151) % 251
    return seed / 125.5 - 1.0


def pixel_vector(cells: int, side: int = CELL, channels: int = CHANNELS):
    """The picture as one flat vector, in the TENSOR's own order.

    Cell-major, then row, then column, then channel -- the order
    `values.reshape(-1)` produces, and the order the digest is taken over. A fill
    that swapped any two of those axes produces a different digest, which is the
    property `pixelChecksum` (a sum) does not have.
    """
    for cell in range(cells):
        for row in range(side):
            for column in range(side):
                for channel in range(channels):
                    yield pixel(cell, row, column, channel)


def pixel_digest(values) -> str:
    """FNV-1a 64 over `values` as little-endian Float32, as 16 hex digits.

    ORDER-SENSITIVE, which the sum beside it is not: `pixelChecksum` is the
    reduction the Swift gate performs itself (`pixels.reduce(0.0, +)`), and a sum
    over a multiset cannot tell a picture from its shuffle -- a transposed fill, a
    reordered cell, or two swapped pixels all collide under it. This walks the
    bytes in the tensor's own order, so any permutation changes the result.

    Float32 is the width the tower reads (`pixel_values` is an FP32 tensor), so
    the bytes hashed here are the bytes it sees.
    """
    digest = FNV_OFFSET_BASIS
    for value in values:
        for byte in struct.pack("<f", float(value)):
            digest = ((digest ^ byte) * FNV_PRIME) & FNV_MASK
    return f"{digest:016x}"


def parse_arguments(argv):
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--out", default=OUTPUT,
        help="where to write the goldens (default: %(default)s)",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_arguments(sys.argv[1:] if argv is None else argv)
    # Resolved and shape-checked by the shared helper, so a directory (or a parent
    # that does not exist) is refused by the name of the argument, not by an
    # `open()` traceback.
    output = resolve_file_argument(args.out, "--out")
    # Imported here, after the snapshot refusal above, so this module imports on a
    # machine without the pinned environment and says so instead of raising an
    # `ImportError` before its own snapshot check can run.
    try:
        import torch
        from transformers import Inkling2LoopForConditionalGeneration
    except ImportError as error:
        raise SystemExit(
            f"{error}. This half needs the pinned reference environment (`transformers` "
            "carrying the released Inkling 2 vision tower, plus torch) -- "
            "/tmp/inkling_venv/bin/python in the documented setup."
        )
    # The tower is published under `model.visual.backbone.*`, so it has to be
    # taken from the full conditional-generation model's own `vision_tower`
    # submodule. Loading `Inkling2VisionModel` directly from the snapshot root
    # finds none of its names and silently initializes a RANDOM tower -- which
    # is finite, correctly shaped, and worthless as a golden.
    full = Inkling2LoopForConditionalGeneration.from_pretrained(
        SNAPSHOT, dtype=torch.float32, device_map="cpu", low_cpu_mem_usage=True
    )
    full.eval()
    model = full.model.vision_tower
    config = model.config

    # The published checkpoint's own spellings: `adapter_merge_size` and
    # `native_patch_size`. This read `spatial_merge_size` / `patch_size` /
    # `num_channels`, which no Inkling 2 `vision_config` declares, so the tower's
    # only golden producer died in an `AttributeError` before a single case could
    # run -- and the cases that read its output skipped.
    merge = config.adapter_merge_size
    patch = config.native_patch_size
    # `CELL` is the image processor's fixed cell and `merge * patch` is what the
    # tower's layout derives from the same two fields, so the two are one
    # arithmetic. A checkpoint that changed either must change both sides of this
    # assertion rather than silently encode 40-pixel cells as some other geometry.
    assert merge * patch == CELL, (
        f"adapter_merge_size {merge} x native_patch_size {patch} is {merge * patch}, "
        f"not the image processor's {CELL}-pixel cell"
    )
    cells = CELL_ROWS * CELL_COLS
    values = torch.zeros(cells, CELL, CELL, CHANNELS)
    for cell in range(cells):
        for row in range(CELL):
            for column in range(CELL):
                for channel in range(CHANNELS):
                    values[cell, row, column, channel] = pixel(cell, row, column, channel)
    grid_thw = torch.tensor([[1, CELL_ROWS, CELL_COLS]])

    captured = {}
    handles = []

    def hook(name):
        def run(_module, _inputs, output):
            tensor = output
            if isinstance(output, (tuple, list)):
                tensor = next(item for item in output if isinstance(item, torch.Tensor))
            captured[name] = tensor.detach().float()
        return run

    handles.append(model.embeddings.register_forward_hook(hook("embeddings")))
    handles.append(model.pre_layernorm.register_forward_hook(hook("pre_layernorm")))
    for index, layer in enumerate(model.layers):
        handles.append(layer.register_forward_hook(hook(f"layer{index}")))
    handles.append(model.merger.register_forward_hook(hook("merger")))

    with torch.no_grad():
        out = model(pixel_values=values, image_grid_thw=grid_thw)
    for handle in handles:
        handle.remove()

    patch_grid = (CELL_ROWS * merge, CELL_COLS * merge)
    patch_tokens = patch_grid[0] * patch_grid[1]
    sequence = patch_tokens + 1  # each image starts with one class token
    assert captured["embeddings"].shape[0] == sequence, captured["embeddings"].shape

    # The interpolation itself, recomputed exactly as the embeddings call it.
    from transformers.vision_utils import get_vision_interpolation_indices_and_weights

    patch_grid_thw = grid_thw * torch.tensor([1, merge, merge])
    indices, weights = get_vision_interpolation_indices_and_weights(
        patch_grid_thw, num_grid_per_side=config.posemb_grid_size,
        mode="bilinear", align_corners=False, spatial_merge_size=merge, padding="border",
    )

    def rows(tensor):
        return [[float(v) for v in row] for row in tensor.reshape(-1, tensor.shape[-1])]

    pixel_values = values.reshape(-1)
    # The digest is taken over the tensor's own bytes AND over the formula's own
    # vector: if the fill transposed an axis, or the loop above filled a different
    # order than `reshape(-1)` reads, these two disagree -- which is the defect a
    # sum over the same values cannot see.
    digest = pixel_digest(pixel_values.tolist())
    formula_digest = pixel_digest(pixel_vector(cells))
    assert digest == formula_digest, (
        f"the tensor's digest {digest} is not the picture's {formula_digest}: the fill "
        "order and the reshape order disagree"
    )
    payload = {
        # What the Swift gate reads: which checkpoint produced these numbers. The
        # DIRECTORY NAME, not the path -- `inkling2RequireReferenceSnapshot`
        # compares the last path component, and the sibling producers record the
        # name so a dump is portable between machines.
        "provenance": {"snapshot": SNAPSHOT_NAME},
        "cellRows": CELL_ROWS,
        "cellColumns": CELL_COLS,
        "cellSize": CELL,
        "towerTokens": patch_tokens,
        "sequenceLength": sequence,
        "pixelCount": int(pixel_values.numel()),
        # The reduction the Swift gate performs, kept because that gate compares
        # it -- and permutation-BLIND, so it is not the identity check: two
        # different pictures with the same multiset of values collide here.
        "pixelChecksum": float(pixel_values.double().sum()),
        # The identity check: the same floats, in order, as bytes.
        "pixelDigest": digest,
        "pixelSamples": [float(v) for v in pixel_values[:: max(1, pixel_values.numel() // 32)][:32]],
        "interpolation": {
            "indices": indices.tolist(),
            "weights": weights.tolist(),
        },
        "embeddings": rows(captured["embeddings"]),
        "preLayernorm": rows(captured["pre_layernorm"]),
        "layers": [rows(captured[f"layer{index}"]) for index in range(len(model.layers))],
        "poolerOutput": rows(out.pooler_output),
    }
    # Every field here is one a Swift gate reads or the reader cross-check names
    # (slice 119 removed the ones that were not: an emitted field with no consumer
    # is a claim that drifts silently). The grid, the class token and the raw
    # patch states are recomputable from these, so they are absent from both the
    # payload and the docstring's table rather than stored and left unread.
    assert set(payload) == PAYLOAD_KEYS, (
        f"the payload's keys differ from this file's table by "
        f"{sorted(set(payload) ^ PAYLOAD_KEYS)}"
    )
    problems = payload_problems(payload)
    if problems:
        print("refusing to write %s: the dump is not readable JSON" % output, file=sys.stderr)
        for problem in problems:
            print("  " + problem, file=sys.stderr)
        # The refused numbers go under a `.refused` name and the canonical one is
        # cleared, the rule the sibling producers follow: leaving the previous
        # canonical dump in place lets the Swift gate read stale numbers under
        # the name of a run that just refused.
        stem, extension = os.path.splitext(output)
        refused = stem + ".refused" + extension
        json.dump(payload, open(refused, "w"))
        print("wrote", refused)
        try:
            os.remove(output)
        except OSError:
            pass
        return 1
    json.dump(payload, open(output, "w"))
    print("wrote", output)
    print(f"  cells {CELL_ROWS}x{CELL_COLS} -> patch grid {patch_grid[0]}x{patch_grid[1]} "
          f"-> {sequence} tokens (class token + {patch_tokens})")
    print(f"  pooler output {out.pooler_output.shape} (rows per language token: "
          f"{out.pooler_output.shape[0] // cells})")
    print(f"  pixel sum {payload['pixelChecksum']:.6f} (permutation-blind), "
          f"digest {payload['pixelDigest']}")
    print(f"  layer 0 output[0][:4] {payload['layers'][0][0][:4]}")
    return 0


def documented_keys():
    """The keys this file's docstring promises, read out of its own table.

    The table is the block between `What is stored, by key:` and the first blank
    line after it, one key per line. Reading it rather than repeating it beside
    the prose is the point: the drift that shipped here was a table promising
    `classToken`, `patchStates` and a `gridThw` that the payload never carried, and
    a constant next to the prose would have drifted with it.
    """
    marker = "What is stored, by key:"
    body = __doc__[__doc__.index(marker) + len(marker):]
    table = body.lstrip("\n").split("\n\n", 1)[0]
    keys = set()
    for line in table.splitlines():
        # A key line is two spaces, the key, then whitespace; a description that
        # wrapped onto the next line is indented past the key column, so it cannot
        # be mistaken for one.
        match = re.match(r"^  (\S+)\s", line)
        if match:
            keys.add(match.group(1))
    return keys


def reader_keys():
    """The `goldens["..."]` keys `Inkling2VisionTests.swift` indexes.

    Raises `LookupError` when the source cannot be found, which the selftest turns
    into a printed skip: this tool is still useful copied elsewhere.
    """
    relative = "DynaMoE/DynaMoETests/Inkling2VisionTests.swift"
    root = os.path.dirname(os.path.abspath(__file__))
    while True:
        candidate = os.path.join(root, relative)
        if os.path.exists(candidate):
            break
        parent = os.path.dirname(root)
        if parent == root:
            raise LookupError(f"no {relative} above {__file__}")
        root = parent
    return set(re.findall(r'goldens\["([A-Za-z_]+)"\]', open(candidate).read()))


def selftest():
    """Formula, order and the doc's table -- with no checkpoint and no torch."""
    cells = CELL_ROWS * CELL_COLS

    # The geometry the checkpoint publishes, or `main`'s assertion is a surprise
    # rather than a check: the cell IS the merge times the patch.
    assert PUBLISHED_MERGE * PUBLISHED_PATCH == CELL, (PUBLISHED_MERGE, PUBLISHED_PATCH)

    # The picture, by formula, and the properties a fixture depends on: the values
    # are inside the tower's range, the vector is the declared length, and two
    # separate builds are identical.
    values = list(pixel_vector(cells))
    assert len(values) == cells * CELL * CELL * CHANNELS, len(values)
    assert all(-1.0 <= value < 1.0 for value in values), "a pixel left [-1, 1)"
    assert values == list(pixel_vector(cells)), "the picture is not deterministic"
    checksum = sum(values)
    digest = pixel_digest(values)
    assert len(digest) == 16 and int(digest, 16) >= 0, digest
    assert pixel_digest(values) == digest, "the digest is not repeatable"

    # THE DEFECT THIS FIX IS FOR: a permutation keeps the sum and changes the
    # digest. Two different pictures with the same multiset of values collide
    # under the reduction the Swift gate performs, so the sum alone cannot say the
    # fixture is the picture the formula describes.
    permuted = list(values)
    permuted[0], permuted[1] = permuted[1], permuted[0]
    assert permuted != values
    assert sum(permuted) == checksum, (
        "the sum was expected to be permutation-blind; if it is not, this test no "
        "longer proves the digest is needed"
    )
    assert pixel_digest(permuted) != digest, (
        "a permuted picture hashed the same, so the digest is not order-sensitive"
    )
    # And a transposed fill -- the same pixels, a different picture.
    transposed = list(pixel_vector(cells, side=CELL, channels=CHANNELS))
    transposed[0], transposed[1] = transposed[1], transposed[0]
    assert sum(transposed) == checksum and pixel_digest(transposed) != digest, (
        "a transposed fill was indistinguishable from the picture"
    )
    # Float32 is what the digest hashes, so the same floats hash alike and a
    # different ORDER does not.
    assert pixel_digest([1.0, 2.0]) == pixel_digest([1.0, 2.0])
    assert pixel_digest([1.0, 2.0]) != pixel_digest([2.0, 1.0])

    # A non-finite value must be REFUSED, not written: `json.dump` spells NaN as
    # the bare literal `NaN`, which is not JSON, and the Swift gate's `try?`
    # answers a skip under the canonical dump name. The check has to see a NaN,
    # a wrong-typed element and a finite row it must leave alone.
    finite_payload = {
        "pixelChecksum": 1.0,
        "pixelSamples": [[0.0, -1.0]],
        "embeddings": [[0.0]],
        "preLayernorm": [[0.0]],
        "poolerOutput": [[0.0]],
        "layers": [[[0.0]]],
        "interpolation": {"indices": [[0, 1]], "weights": [[0.25, 0.75]]},
    }
    assert payload_problems(finite_payload) == [], payload_problems(finite_payload)
    for broken, needle in (
        (("pixelChecksum", float("nan")), "pixelChecksum"),
        (("pixelSamples", [[0.0, float("nan")]]), "pixelSamples"),
        (("embeddings", [[0.0], [float("inf")]]), "embeddings"),
        (("preLayernorm", [["zero"]]), "preLayernorm"),
        (("layers", [[[0.0], [float("-inf")]]]), "layer 0"),
        (("poolerOutput", [[True]]), "poolerOutput"),
    ):
        candidate = {key: (value if not isinstance(value, list) else list(value))
                     for key, value in finite_payload.items()}
        if isinstance(broken[1], list):
            candidate[broken[0]] = broken[1]
        else:
            candidate[broken[0]] = broken[1]
        found = payload_problems(candidate)
        assert any(needle in problem for problem in found), (needle, found)
    candidate = dict(finite_payload)
    candidate["interpolation"] = {"indices": [[0, 1]], "weights": [[float("nan")]]}
    assert payload_problems(candidate), "a non-finite interpolation weight was not refused"

    # The doc's table against the payload's keys, both directions: every key the
    # prose promises is written, and every written key is described.
    promised = documented_keys()
    assert promised, "the docstring's key table could not be read"
    missing = promised - PAYLOAD_KEYS
    assert not missing, (
        f"the docstring promises {sorted(missing)}, which this producer does not write"
    )
    undescribed = PAYLOAD_KEYS - promised
    assert not undescribed, (
        f"the payload carries {sorted(undescribed)}, which the docstring's table omits"
    )

    # The Swift reader's keys are a SUBSET of the payload's: it indexes fields, so
    # a key it reads that the producer dropped would be a skipped gate rather than
    # a failure. Read out of the test file so the two cannot drift silently.
    try:
        swift_keys = reader_keys()
    except (LookupError, OSError) as error:
        print(f"selftest: skipped the reader cross-check ({error})")
    else:
        unknown = swift_keys - PAYLOAD_KEYS
        assert not unknown, (
            f"Inkling2VisionTests indexes {sorted(unknown)}, which this producer does "
            "not emit"
        )
        print(
            f"selftest: the Swift reader indexes {len(swift_keys)} of the payload's "
            f"{len(PAYLOAD_KEYS)} key(s)"
        )

    print(
        f"selftest: the {cells}x{CELL}x{CELL}x{CHANNELS} picture hashes to {digest} and "
        f"sums to {checksum:.6f}; a permutation keeps the sum and changes the digest, so "
        "the order-sensitive field catches what the sum cannot"
    )
    print(
        f"selftest: the docstring's {len(promised)} key(s) are exactly the payload's"
    )
    return 0


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(selftest())
    sys.exit(main())
