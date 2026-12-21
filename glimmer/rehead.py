"""Switch a packaged Genesis Glimmer checkpoint to the native output head ("cabeza": "nativa").

boundary.safetensors gets Glimmer's native lm_head W and its real final gain g, copied from the
SHA-verified BF16 source. Every other boundary tensor stays byte-identical. config.json records
cabeza = nativa. The draft config drops inv_g_final, which only the folded head needed.
Usage: rehead.py /work/target /work/draft
"""
import hashlib
import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parent
SRC = Path("/bf16")
KEYS = ("lm_head.weight", "model.language_model.norm.weight")


def source_tensor(key):
    shard = json.loads((SRC / "model.safetensors.index.json").read_text())["weight_map"][key]
    meta = json.loads((ROOT / "target.json").read_text())["shards"][shard]
    with (SRC / shard).open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != meta["sha256"]:
            raise ValueError("checksum " + shard)
    with safe_open(str(SRC / shard), framework="pt") as f:
        return f.get_tensor(key)


def main(target, draft):
    target, draft = Path(target), Path(draft)
    path = target / "boundary.safetensors"
    out = {}
    with safe_open(str(path), framework="pt") as f:
        meta = f.metadata()
        for k in f.keys():
            out[k] = f.get_tensor(k)
    for k in KEYS:
        new = source_tensor(k)
        if new.shape != out[k].shape or new.dtype != out[k].dtype:
            raise ValueError(f"{k}: {tuple(new.shape)} {new.dtype} vs {tuple(out[k].shape)} {out[k].dtype}")
        out[k] = new.contiguous()
    g = out["model.language_model.norm.weight"].float()
    print(f"final gain: min |g| {float(g.abs().min()):.3g}, negative {int((g < 0).sum())}", flush=True)
    tmp = path.with_suffix(".tmp")
    save_file(out, str(tmp), metadata=meta)
    tmp.rename(path)
    cfg = json.loads((target / "config.json").read_text())
    cfg["genesis_rotacion"]["cabeza"] = "nativa"
    (target / "config.json").write_text(json.dumps(cfg, indent=2, allow_nan=False))
    dcfg = json.loads((draft / "config.json").read_text())
    dcfg["genesis_rotacion"].pop("inv_g_final", None)
    dcfg["genesis_rotacion"]["cabeza"] = "nativa"
    (draft / "config.json").write_text(json.dumps(dcfg, indent=2, allow_nan=False))
    print("native head written", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
