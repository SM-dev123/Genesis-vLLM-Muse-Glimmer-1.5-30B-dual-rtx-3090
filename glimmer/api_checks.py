"""OpenAI API checks for the served Glimmer: chat content, streaming, reasoning split and a tool call.
Usage: api_checks.py URL"""
import json
import sys
import urllib.request

url = sys.argv[1]
M = "muse-glimmer-1.5-30b"


def post(body, stream=False):
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    resp = urllib.request.urlopen(req, timeout=600)
    if not stream:
        return json.loads(resp.read())
    content, reasoning, calls = "", "", []
    for raw in resp:
        line = raw.decode().strip()
        if not line.startswith("data: ") or line == "data: [DONE]":
            continue
        for c in json.loads(line[6:]).get("choices", []):
            d = c.get("delta", {})
            content += d.get("content") or ""
            reasoning += d.get("reasoning") or d.get("reasoning_content") or ""
            calls += d.get("tool_calls") or []
    return content, reasoning, calls


bad = 0
for q, want in (("Reply with the single word BLUE.", "BLUE"), ("What is 17*23? Reply with the number only.", "391")):
    m = post({"model": M, "messages": [{"role": "user", "content": q}], "temperature": 0, "reasoning_effort": "low",
              "max_tokens": 256})["choices"][0]["message"]
    s = post({"model": M, "messages": [{"role": "user", "content": q}], "temperature": 0, "reasoning_effort": "low",
              "max_tokens": 256, "stream": True}, stream=True)
    ok = (m.get("content") or "").strip().rstrip(".") == want and s[0].strip().rstrip(".") == want and bool(s[1])
    bad += not ok
    print(("OK " if ok else "BAD"), repr(m.get("content")), "| stream", repr(s[0]), "| reasoning", repr(s[1][:60]))
W = {"type": "function", "function": {"name": "get_weather", "description": "Get the weather for a city",
     "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}
d = post({"model": M, "messages": [{"role": "user", "content": "What is the weather in Paris right now?"}], "tools": [W],
          "tool_choice": "auto", "temperature": 0, "reasoning_effort": "low", "max_tokens": 256})
c = d["choices"][0]
calls = [(t["function"]["name"], json.loads(t["function"]["arguments"])) for t in (c["message"].get("tool_calls") or [])]
ok = c["finish_reason"] == "tool_calls" and calls and calls[0][0] == "get_weather" and calls[0][1].get("city") == "Paris"
bad += not ok
print(("OK " if ok else "BAD"), "tool call", c["finish_reason"], calls)

# Image input: the stock vision tower with the rotated vision projection (package_weights.py).
import base64
import io

from PIL import Image, ImageDraw

img = Image.new("RGB", (448, 448), "white")
ImageDraw.Draw(img).ellipse((96, 96, 352, 352), fill=(220, 20, 20))
buf = io.BytesIO()
img.save(buf, format="PNG")
url_img = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
d = post({"model": M, "temperature": 0, "reasoning_effort": "low", "max_tokens": 256, "messages": [{"role": "user",
          "content": [{"type": "image_url", "image_url": {"url": url_img}},
                      {"type": "text", "text": "What color is the circle? Answer with one word."}]}]})
answer = (d["choices"][0]["message"].get("content") or "").strip().lower()
ok = "red" in answer
bad += not ok
print(("OK " if ok else "BAD"), "image", repr(answer), d["usage"]["prompt_tokens"], "prompt tokens")
print("API PASS" if not bad else f"API FAIL {bad}")
