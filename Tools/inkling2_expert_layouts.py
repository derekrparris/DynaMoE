#!/usr/bin/env python3
"""Print the published checkpoint's OWN expert-layout declaration.

`Inkling2Conformance.expertLayout` is `.verifiedAgainstReference`, and until
slice 128 the only committed witness for it was a SYNTHETIC fixture whose
expected values came from the same rule the fixture exercised. The gate's
promise is stronger than that: the checkpoint DECLARES which layers are NVFP4
and which are MXFP8, and the port infers the layout from the stored dtypes
instead. This script reads both facts off the snapshot and prints them as the
table the Swift case carries:

    layer range          hf_quant_config.json's `compute_dtype` for the group
                         whose tensors are `model.llm.layers.N.mlp.experts.*`
    value/scale dtypes   the shard HEADER's `dtype` for w13/w13_scale/w2/w2_scale
    widths               the shard header's trailing dimension, which is what
                         the layout's `packedInputWidth`/`scaleInputWidth` say

Only the safetensors headers are read (a few kilobytes a shard), so 19.5 GB is
not loaded and no reference environment is needed. The snapshot path defaults to
the PINNED `models--thinkingmachines--Inkling-2-Mini` revision (through the
shared resolver, so an unpinned substitution refuses unless
INKLING_ALLOW_OTHER_SNAPSHOT=1), and any other directory may be passed.

The test's point is the disagreement it would catch: a checkpoint that declares
`nvfp4` and stores E4M3 values is a bug in the declaration OR in the port's
inference, and either way a load must not proceed on a guess.

    python3 Tools/inkling2_expert_layouts.py [snapshot]
"""
import json
import os
import re
import struct
import sys

from inkling2_snapshot import resolve_snapshot, snapshot_from_environment


def header(path):
    with open(path, "rb") as handle:
        size = struct.unpack("<Q", handle.read(8))[0]
        return json.loads(handle.read(size))


def main(argv):
    if len(argv) > 1:
        snapshot = argv[1]
    else:
        # The PINNED revision, through the shared resolver, like every other
        # producer: choosing "whatever sorted last" let this table describe a
        # different snapshot than the dumps and gates it is pasted beside, with
        # nothing in its output saying which one it read. The resolver refuses an
        # unpinned substitution unless INKLING_ALLOW_OTHER_SNAPSHOT=1, and labels
        # the run when it makes one.
        snapshot = resolve_snapshot(snapshot_from_environment(), argv=argv[1:])
        if not os.path.isdir(snapshot):
            print("no snapshot at", snapshot, file=sys.stderr)
            return 1
    index = json.load(open(os.path.join(snapshot, "model.safetensors.index.json")))
    weight_map = index["weight_map"]
    quant = json.load(open(os.path.join(snapshot, "hf_quant_config.json")))
    declared = {}
    for group in quant["model"]["parameter_groups"]:
        names = group.get("tensors", [])
        if not any(".mlp.experts." in name for name in names):
            continue
        for name in names:
            match = re.search(r"layers\.(\d+)\.", name)
            if match:
                declared.setdefault(int(match.group(1)), set()).add(group["compute_dtype"])
    headers = {}
    for layer in sorted(declared):
        prefix = "model.llm.layers.%d.mlp.experts." % layer
        row = []
        for suffix in ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale"):
            name = prefix + suffix
            shard = os.path.join(snapshot, weight_map[name])
            if shard not in headers:
                headers[shard] = header(shard)
            entry = headers[shard][name]
            row.append((entry["dtype"], entry["shape"][-1]))
        layouts = sorted(declared[layer])
        if len(layouts) != 1:
            print("layer %d is declared by %d groups: %s" % (layer, len(layouts), layouts),
                  file=sys.stderr)
            return 1
        print("layer %2d %-6s %s" % (layer, layouts[0], " ".join("%s/%d" % pair for pair in row)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
