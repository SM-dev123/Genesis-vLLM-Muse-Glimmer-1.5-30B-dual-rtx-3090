#!/usr/bin/env bash
# Decode benchmark (code, prose, agent prompts at 1 and 4 streams) with DFlash2 acceptance from /metrics.
# Usage: bench.sh [PORT]
set -euo pipefail
cd "$(dirname "$0")"
port=${1:-8000}
metrics() { curl -s "http://127.0.0.1:$port/metrics" | awk '/^vllm:spec_decode_num_(drafts|draft_tokens|accepted_tokens)_total/ {split($1,a,"{"); print a[1], $2}'; }
before=$(metrics)
python3 bench_decode.py "$port" 1 muse-glimmer-1.5-30b
python3 bench_decode.py "$port" 4 muse-glimmer-1.5-30b
after=$(metrics)
python3 - "$before" "$after" <<'PY'
import sys
def parse(s):
    return {k: float(v) for k, v in (l.split() for l in s.strip().splitlines())}
b, a = parse(sys.argv[1]), parse(sys.argv[2])
d = {k.split("num_")[1].replace("_total", ""): a[k] - b.get(k, 0) for k in a}
print(f"drafts {d['drafts']:.0f}, draft tokens {d['draft_tokens']:.0f}, accepted {d['accepted_tokens']:.0f}, "
      f"accepted per step {d['accepted_tokens'] / max(d['drafts'], 1):.2f}, tokens per step {1 + d['accepted_tokens'] / max(d['drafts'], 1):.2f}")
PY
