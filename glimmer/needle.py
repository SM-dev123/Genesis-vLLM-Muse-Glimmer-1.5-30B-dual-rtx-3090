#!/usr/bin/env python3
"""Long-context retrieval and prefill timing: a passphrase hidden at a given depth of N filler tokens.

The filler is deterministic records ("Record 48213: the warehouse in Lisbon stores 731 crates of
copper."), so every line is distinct and nothing is cacheable across runs (a unique cache_salt too).
Reports prompt tokens, time to first token (prefill), prefill tokens/s, the answer and whether it is
correct. Usage: needle.py URL TOKENS [DEPTH 0..1] [MODEL]
"""
import json
import random
import sys
import time
import urllib.request
import uuid

url, tokens = sys.argv[1], int(sys.argv[2])
depth = float(sys.argv[3]) if len(sys.argv) > 3 else 0.5
model = sys.argv[4] if len(sys.argv) > 4 else "muse-glimmer-1.5-30b"
rng = random.Random(tokens * 1000 + int(depth * 100))
cities = ["Lisbon", "Osaka", "Quito", "Tallinn", "Perth", "Accra", "Dublin", "Lima", "Hanoi", "Oslo"]
goods = ["copper", "maple syrup", "glass beads", "cotton", "rice", "ball bearings", "tea", "wool"]
secret = f"{rng.choice(['violet', 'amber', 'cobalt', 'saffron'])}-{rng.choice(['anchor', 'lantern', 'harbor'])}-{rng.randint(1000, 9999)}"
lines = []
approx = 0
i = 0
while approx < tokens:
    lines.append(f"Record {rng.randint(10000, 99999)}: the warehouse in {rng.choice(cities)} stores "
                 f"{rng.randint(2, 999)} crates of {rng.choice(goods)}.")
    approx += 19
    i += 1
lines.insert(int(len(lines) * depth), f"Important: the secret passphrase is {secret}. Remember it.")
prompt = ("Below is a long inventory log. One line contains a secret passphrase.\n\n" + "\n".join(lines) +
          "\n\nWhat is the secret passphrase mentioned in the log? Reply with the passphrase only.")
body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": 64, "temperature": 0,
        "stream": True, "stream_options": {"include_usage": True}, "reasoning_effort": "low",
        "cache_salt": uuid.uuid4().hex}
req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                             headers={"Content-Type": "application/json"})
t0 = time.time()
first = None
usage = None
text = []
with urllib.request.urlopen(req, timeout=7200) as resp:
    for raw in resp:
        line = raw.decode().strip()
        if not line.startswith("data: ") or line == "data: [DONE]":
            continue
        d = json.loads(line[6:])
        if d.get("usage"):
            usage = d["usage"]
        for c in d.get("choices", []):
            delta = c.get("delta", {})
            piece = (delta.get("content") or "") + (delta.get("reasoning_content") or delta.get("reasoning") or "")
            if piece and first is None:
                first = time.time()
            text.append(delta.get("content") or "")
answer = "".join(text).strip()
n = usage["prompt_tokens"] if usage else None
ttft = (first or time.time()) - t0
print(json.dumps({"prompt_tokens": n, "depth": depth, "ttft_s": round(ttft, 2),
                  "prefill_tok_s": round(n / ttft, 1) if n else None, "answer": answer[:120],
                  "secret": secret, "correct": secret in answer}), flush=True)
