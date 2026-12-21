#!/usr/bin/env python3
"""Compare two conversions layer by layer: identical 4-bit codes per matrix, scale differences and
each layer's measured local error. Usage: compare_layers.py DIR_A DIR_B [layers...]"""
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file

a, b = Path(sys.argv[1]), Path(sys.argv[2])
layers = [int(x) for x in sys.argv[3:]] or sorted(m["layer"] for m in json.loads((a / "measurements.json").read_text())["layers"])
ma = {m["layer"]: m for m in json.loads((a / "measurements.json").read_text())["layers"]}
mb = {m["layer"]: m for m in json.loads((b / "measurements.json").read_text())["layers"]}
shift = torch.arange(0, 32, 4, dtype=torch.int32)
for i in layers:
    ta, tb = load_file(str(a / f"layer-{i:02}.safetensors")), load_file(str(b / f"layer-{i:02}.safetensors"))
    if set(ta) != set(tb):
        raise SystemExit(f"layer {i}: different tensor sets")
    same_codes, total_codes, worst_scale, other_diff = 0, 0, 0.0, []
    for k in sorted(ta):
        if k.endswith(".weight_packed"):
            ca = ((ta[k][..., None] >> shift) & 15)
            cb = ((tb[k][..., None] >> shift) & 15)
            same_codes += int((ca == cb).sum())
            total_codes += ca.numel()
        elif k.endswith(".weight_scale"):
            sa, sb = ta[k].float(), tb[k].float()
            worst_scale = max(worst_scale, float(((sa - sb).abs() / sa.abs().clamp_min(1e-12)).max()))
        elif not torch.equal(ta[k], tb[k]):
            other_diff.append(k.split("layers.")[1])
    print(f"layer {i:2d}: identical 4-bit codes {100 * same_codes / total_codes:.4f}% | worst scale rel diff {worst_scale:.2e} | "
          f"local error {ma[i]['local_error']} vs {mb[i]['local_error']} | other tensors differing: {other_diff or 'none'}")
