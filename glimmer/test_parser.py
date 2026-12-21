"""muse_glimmer parsing as the OpenAI server composes it (ParserManager.get_parser), non-stream and
token-by-token stream, on outputs written the way the served weights write them (genesis_glimmer/parser.py)
and in the template's own format."""
from transformers import AutoTokenizer

from vllm._genesis.glimmer.parser import install
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.parser import ParserManager

install()
import os
# Glimmer's tokenizer: the converted target in work/, else the BF16 folder mounted by sandbox.sh
tok = AutoTokenizer.from_pretrained(next(p for p in ("/work/target", "/bf16") if os.path.isdir(p)))
W = {"type": "function", "function": {"name": "get_weather", "description": "w", "parameters": {
     "type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}
ATEM = ('<atem:function_calls>\n<atem:invoke name="get_weather">\n<atem:parameter name="city">Paris</atem:parameter>\n'
        '</atem:invoke>\n</atem:function_calls>')
cases = {
    # name: (generated text, tools, want reasoning, want content, want tool arguments or None)
    "bare_answer": (" to=self<|message|>Simple question.<|eom|><|start|>assistant<|message|>BLUE<|eot|>", None,
                    "Simple question.", "BLUE", None),
    "bare_answer_unterminated": (" to=self<|message|>We need answer single word BLUE.<|eom|><|start|>assistant"
                                 "<|message|>BLUE", None, "We need answer single word BLUE.", "BLUE", None),
    "bare_number_tools": (" to=self<|message|>17*23 = 391.<|eom|><|start|>assistant<|message|>391", [W],
                          "17*23 = 391.", "391", None),
    "tagged_answer": (" to=self<|message|>Hm.<|eom|><|start|>assistant to=user<|message|>Paris.<|eot|>", None,
                      "Hm.", "Paris.", None),
    "no_reasoning_bare": ("<|message|>Just the answer.<|eot|>", None, "", "Just the answer.", None),
    "bare_multiline": (" to=self<|message|>Plan.<|eom|><|start|>assistant<|message|>1. a\n2. b<|eot|>", [W],
                       "Plan.", "1. a\n2. b", None),
    "served_tool_call": (" to=self<|message|>Need answer weather Paris. Must call get_weather city Paris.<|eom|>"
                         "<|start|>assistant<|message|>I’ll check the current weather for Paris.<|eom|>"
                         "<|start|>assistant<|message|>get_weather<|message|>" + ATEM, [W],
                         "Need answer weather Paris. Must call get_weather city Paris.",
                         "I’ll check the current weather for Paris.", {"city": "Paris"}),
    "served_tool_call_no_preamble": (" to=self<|message|>Call it.<|eom|><|start|>assistant<|message|>get_weather"
                                     "<|message|>" + ATEM, [W], "Call it.", "", {"city": "Paris"}),
    "template_tool_call": (" to=self<|message|>Need weather.<|eom|><|start|>assistant to=get_weather<|message|>"
                           + ATEM + "<|eom|>", [W], "Need weather.", "", {"city": "Paris"}),
}
bad = 0
P = ParserManager.get_parser(tool_parser_name="muse_glimmer", reasoning_parser_name="muse_glimmer",
                             enable_auto_tools=True)
import json
for name, (gen, tools, want_r, want_c, want_args) in cases.items():
    req = ChatCompletionRequest(model="m", messages=[{"role": "user", "content": "q"}], tools=tools,
                                tool_choice="auto" if tools else None)
    ids = tok.encode(gen, add_special_tokens=False)
    r, c, tc = P(tok, req.tools).parse(gen, req, enable_auto_tools=True, model_output_token_ids=ids)
    ps = P(tok, req.tools)
    sr, sc, calls, contents = "", "", [], []
    for i, t in enumerate(ids):
        d = ps.parse_delta(tok.decode([t]), [t], req, finished=(i == len(ids) - 1))
        if d is None:
            continue
        sr += getattr(d, "reasoning", None) or getattr(d, "reasoning_content", None) or ""
        if d.content:
            sc += d.content
            contents.append(d.content)
        calls += [x for x in (d.tool_calls or []) if x.function and x.function.name]
    args = json.loads(tc[0].arguments) if tc else None
    sargs = json.loads(calls[0].function.arguments) if calls else None
    leak = any(x in sc for x in ("<|", "to=", "atem", "get_weather"))
    ok = ((r or "") == want_r and (c or "") == want_c and args == want_args and sr == want_r and sc == want_c
          and sargs == want_args and not leak)
    bad += not ok
    print(f"{'OK ' if ok else 'BAD'} {name}: parse r={r!r:.50} c={c!r} args={args} | stream r={sr!r:.50} "
          f"c={sc!r} args={sargs}{' LEAK' if leak else ''}", flush=True)
print("PARSER PASS" if not bad else f"PARSER FAIL {bad}", flush=True)
