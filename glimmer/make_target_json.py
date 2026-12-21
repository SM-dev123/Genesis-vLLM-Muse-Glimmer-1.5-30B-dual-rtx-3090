#!/usr/bin/env python3
"""Pin any Muse Glimmer 1.5 30B BF16 release for the conversion scripts.

Writes target.json (size and SHA-256 of every weight shard, which weights.py verifies before converting)
and copies the release's tokenizer.json and chat_template.jinja into work/ for calibration.py and the
fidelity tools. Works for Meta's BF16 release and for any fine-tune or abliteration with the same
architecture (52 layers, width 6656, 32 query / 2 KV heads, 2048-token windows on 3 of every 4 layers).

Usage: make_target_json.py BF16_DIR [--repo NAME] [--revision REV]
  --repo / --revision are only recorded (measurements.json carries the revision). For a Hugging Face
  download, pass the repo id and the commit you downloaded.
"""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXPECT = dict(hidden_size=6656, intermediate_size=19968, head_dim=128, num_hidden_layers=52,
              num_attention_heads=32, num_key_value_heads=2, sliding_window=2048)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bf16", type=Path)
    ap.add_argument("--repo", default="local")
    ap.add_argument("--revision", default="local")
    args = ap.parse_args()
    src = args.bf16
    text = json.loads((src / "config.json").read_text()).get("text_config", {})
    wrong = {k: (text.get(k), v) for k, v in EXPECT.items() if text.get(k) != v}
    if wrong:
        sys.exit(f"{src} is not a Muse Glimmer 1.5 30B checkpoint: {wrong}")
    index = json.loads((src / "model.safetensors.index.json").read_text())
    shards = {}
    for name in sorted(set(index["weight_map"].values())):
        path = src / name
        with path.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        shards[name] = {"sha256": digest, "size": path.stat().st_size}
        print(f"{name}  {path.stat().st_size / 1e9:6.2f} GB  {digest[:16]}", flush=True)
    out = {"repo": args.repo, "revision": args.revision, "shards": shards}
    (ROOT / "target.json").write_text(json.dumps(out, indent=1) + "\n")
    work = ROOT / "work"
    work.mkdir(exist_ok=True)
    for name in ("tokenizer.json", "chat_template.jinja"):
        shutil.copyfile(src / name, work / name)
    print(f"target.json: {len(shards)} shards; tokenizer.json and chat_template.jinja copied to work/")


if __name__ == "__main__":
    main()
