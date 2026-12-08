#!/usr/bin/env python3
"""Reference goldens for Inkling 2's still-image tower.

The text path has a reference dump per visit, per message channel and for the
final read; the vision tower needs the same thing before a Swift/Metal port can
be checked, because a tower that merely produces finite numbers of the right
shape runs at full speed and answers nonsense.

What is dumped, all from the RELEASED `Inkling2VisionModel` on the checkpoint's
own weights in FP32 (the stored tensors are BF16, so an FP32 load is exactly
what a BF16 read widens to -- there is no rounding to hide behind here):

  gridThw         one image, `[t, rows, cols]` in LANGUAGE-token cells
  pixels          the `pixel_values` tensor's checksum and a few samples: the
                  exact input must be rebuilt by formula, not shipped
  interp          the position-embedding gather indices and weights, so the
                  bilinear resample is pinned separately from the tower
  classToken      `class_embedding + cls_position_embedding`
  embeddings      patch embeddings + interpolated position embeddings, with the
                  class token in front (what `pre_layernorm` receives)
  preLayernorm    after `backbone.ln_pre`
  layers          every encoder layer's full output
  patchStates     the patch rows the merger consumes
  poolerOutput    the merged, projected rows the language model receives

    /tmp/inkling_venv/bin/python Tools/inkling2_vision_goldens.py

Writes `/tmp/inkling2_vision_goldens.json`. The Swift side rebuilds the pixels
from the same formula and asserts them against `pixels.checksum` before it
compares a single activation, so a fixture that drifted cannot pass quietly.
"""
import json
import os

# torch and transformers are imported INSIDE `main`, after the snapshot refusal,
# for the same reason the sibling producers do: the module has to import on a
# machine that has neither, so a missing reference environment is a sentence this
# script prints rather than a traceback at import time that hides the snapshot
# check. `--selftest`-free is not the goal here; a clear refusal is.

# Resolved rather than written down, with an override for another revision or a
# copy outside the hub cache: an absolute home directory makes this run on one
# machine only.
SNAPSHOT = (
    os.environ.get("INKLING_SNAPSHOT")
    or os.environ.get("INKLING2_SNAPSHOT")
    or os.path.expanduser(
        "~/.cache/huggingface/hub/"
        "models--thinkingmachines--Inkling-2-Mini/snapshots/"
        "c9d028302cd0f035fdf8e7e91f089a4ce94d2195"
    )
)
# What the dump records as its provenance: the DIRECTORY NAME, not the path,
# because the Swift gate (`inkling2RequireReferenceSnapshot`) compares it with
# `inkling2SnapshotDirectory().lastPathComponent` and a home directory is not a
# stable part of a checkpoint's identity. `inkling2_logits_ref.py` records the
# same field the same way.
SNAPSHOT_NAME = os.path.basename(os.path.normpath(SNAPSHOT))
OUTPUT = "/tmp/inkling2_vision_goldens.json"

# Refused here rather than inside transformers' loader: a dump produced against
# a directory that is not the checkpoint would carry a provenance the Swift
# gate compares and could not match.
if not os.path.isdir(SNAPSHOT):
    raise SystemExit(
        "the snapshot directory does not exist: " + SNAPSHOT + "\n"
        "set INKLING_SNAPSHOT to the checkpoint's snapshot directory"
    )

# One image, in language-token cells. Three rows by two columns keeps the grid
# asymmetric on purpose: a transposed row/column order passes on a square one.
CELL_ROWS, CELL_COLS = 3, 2
CELL = 40  # pixels per side, the image processor's fixed cell
# RGB, and hardcoded rather than read from the config: the checkpoint's
# `vision_config` declares no channel key at all (`native_patch_size`,
# `adapter_merge_size`, `posemb_grid_size`, ... and nothing about channels), and
# the port's own `Inkling2VisionLayout.channels` is 3 for the same reason. Reading
# `config.num_channels` was the line that made this producer unrunnable against
# the published checkpoint, so the tower goldens could never be regenerated.
CHANNELS = 3


def pixel(cell: int, row: int, column: int, channel: int) -> float:
    """The deterministic picture both sides build. Must match the Swift helper."""
    seed = ((cell * 131 + row) * 137 + column * 149 + channel * 151) % 251
    return seed / 125.5 - 1.0


def main():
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
    # Every field here is one a Swift gate reads (slice 119 removed the ones that
    # were not: an emitted field with no consumer is a claim that drifts
    # silently). `patchGrid`, the class token and the raw patch states are all
    # recomputable from these, so they are printed rather than stored.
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
        "pixelChecksum": float(pixel_values.double().sum()),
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
    json.dump(payload, open(OUTPUT, "w"))
    print("wrote", OUTPUT)
    print(f"  cells {CELL_ROWS}x{CELL_COLS} -> patch grid {patch_grid[0]}x{patch_grid[1]} "
          f"-> {sequence} tokens (class token + {patch_tokens})")
    print(f"  pooler output {out.pooler_output.shape} (rows per language token: "
          f"{out.pooler_output.shape[0] // cells})")
    print(f"  pixel checksum {payload['pixelChecksum']:.6f}")
    print(f"  layer 0 output[0][:4] {payload['layers'][0][0][:4]}")


if __name__ == "__main__":
    main()
