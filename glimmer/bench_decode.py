#!/usr/bin/env python3
# Decode benchmark: streams chat completions against a vLLM port, reports decode tok/s (after first token).
import json, sys, time, urllib.request, concurrent.futures
port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
streams = int(sys.argv[2]) if len(sys.argv) > 2 else 1
MODEL = sys.argv[3] if len(sys.argv) > 3 else "muse-glimmer-1.5-30b"
PROMPTS = {
  "code": "Write a Python LRU cache class with get/put in O(1) using a dict and a doubly linked list, then pytest tests for it. Code only.",
  "prose": "Write a 350-word short story about a lighthouse keeper who finds a message in a bottle.",
  "agent": "You are a coding agent. Explain step by step how you would debug a Python web service that returns HTTP 500 only under concurrent load, including the exact shell commands you would run.",
}
def run(name, prompt):
    body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}], "max_tokens": 700,
            "temperature": 0, "stream": True, "stream_options": {"include_usage": True}, "reasoning_effort": "low"}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time(); first = None; usage = None; text = []
    with urllib.request.urlopen(req, timeout=600) as resp:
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
                if piece:
                    if first is None:
                        first = time.time()
                    text.append(delta.get("content") or "")
    t1 = time.time()
    n = usage["completion_tokens"]
    return name, n, first - t0, n / (t1 - first), "".join(text)
results = {}
for name, prompt in PROMPTS.items():
    with concurrent.futures.ThreadPoolExecutor(streams) as pool:
        t0 = time.time()
        outs = list(pool.map(lambda _: run(name, prompt), range(streams)))
        wall = time.time() - t0
    toks = sum(o[1] for o in outs)
    per = [round(o[3], 1) for o in outs]
    print(f"{name:6s} C{streams}: tokens={toks} ttft={outs[0][2]:.2f}s per-stream decode={per} aggregate={toks / wall:.1f} tok/s")
    results[name] = outs[0][4]
json.dump(results, open(f"/tmp/glimmer-bench-out-{port}-c{streams}.json", "w"))

