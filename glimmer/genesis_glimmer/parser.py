# SPDX-License-Identifier: Apache-2.0
"""Channel headers written the way the served Glimmer weights write them.

Some community Glimmer BF16 releases were LoRA-polished on
"to=self<|message|>...<|eom|><|start|>assistant<|message|>...<|eot|>" and write the rest of their turn
with bare headers. Measured on the BF16 weights with the stock math and reproduced by
the served W4A8 model:

  final answer   <|start|>assistant<|message|>BLUE                  (template: to=user)
  preamble       <|start|>assistant<|message|>I'll check ...<|eom|>  (template: to=commentary)
  tool call      <|start|>assistant<|message|>get_weather<|message|><atem:function_calls>...
                                                                      (template: to=get_weather)

vLLM 0.29.0's muse_glimmer parsers expect "to=<recipient><|message|>": the reasoning parser dropped the
answer (empty content) and neither parser found the tool call. Both parsers now read the generated
assistant turn through tag_headers(), which only rewrites headers and never touches a body:

  1. "<|message|>NAME<|message|>" (bare header, single identifier body) -> " to=NAME<|message|>"
  2. while streaming, a trailing bare header whose body is still only identifier characters becomes the
     partial header " to=NAME", which both parsers already hold back, so a tool name never streams as
     content; complete output and the end-of-stream flush skip this step
  3. any other bare "<|message|>" -> " to=user<|message|>" (what the stock tool parser already assumes)

Headers that carry a recipient are unchanged, so the template's own format parses exactly as before.
"""
from __future__ import annotations

import regex as re

from vllm.logger import init_logger

log = init_logger("vllm.genesis_glimmer")
_NAME = r"[A-Za-z0-9_.\-]"
_BARE = r"(?<!to=[^\s<]+)<\|message\|>"
_RECIPIENT_AS_BODY = re.compile(_BARE + r"(" + _NAME + r"+)<\|message\|>")
_OPEN_NAME = re.compile(_BARE + r"(" + _NAME + r"*)$")
_BARE_RE = re.compile(_BARE)


def tag_headers(text: str, final: bool) -> str:
    """Rewrite the bare headers of a generated assistant turn (never prompt text)."""
    if "<|message|>" not in text:
        return text
    text = _RECIPIENT_AS_BODY.sub(r" to=\1<|message|>", text)
    if not final:
        text = _OPEN_NAME.sub(r" to=\1", text)
    return _BARE_RE.sub(" to=user<|message|>", text)


def install() -> None:
    from vllm.reasoning import muse_glimmer_reasoning_parser as rm
    from vllm.tool_parsers import muse_glimmer_tool_parser as tm
    rcls, tcls = rm.MuseGlimmerReasoningParser, tm.MuseGlimmerToolParser
    if getattr(rcls, "_glimmer_headers", False):
        return
    r_extract, r_stream = rcls.extract_reasoning, rcls.extract_reasoning_streaming
    r_fallback = rcls.get_streaming_fallback_content
    t_extract, t_stream = tcls.extract_tool_calls, tcls.extract_tool_calls_streaming

    def _scoped_turn(c, text):
        # Stock _scoped_turn with the current assistant turn rewritten before the reasoning strip. The
        # turn is cut first, so user, system and tool headers of the prompt are never rewritten.
        scoped = tag_headers(rm._current_assistant_turn(text), final=False)
        scoped = rm._STRIP_REASONING_RE.sub("", scoped)
        return rm._STRIP_OPEN_REASONING_RE.sub("", scoped)

    def extract_reasoning(self, model_output, request):
        return r_extract(self, tag_headers(model_output, final=True), request)

    def extract_reasoning_streaming(self, previous_text, current_text, delta_text, *ids):
        return r_stream(self, tag_headers(previous_text, final=False), tag_headers(current_text, final=False),
                        delta_text, *ids)

    def get_streaming_fallback_content(self, previous_text, request):
        return r_fallback(self, tag_headers(previous_text, final=True), request)

    def extract_tool_calls(self, model_output, request):
        return t_extract(self, tag_headers(model_output, final=True), request)

    def extract_tool_calls_streaming(self, previous_text, current_text, delta_text, *rest):
        return t_stream(self, tag_headers(previous_text, final=False), tag_headers(current_text, final=False),
                        delta_text, *rest)

    rcls._scoped_turn = classmethod(_scoped_turn)
    rcls.extract_reasoning = extract_reasoning
    rcls.extract_reasoning_streaming = extract_reasoning_streaming
    rcls.get_streaming_fallback_content = get_streaming_fallback_content
    tcls.extract_tool_calls = extract_tool_calls
    tcls.extract_tool_calls_streaming = extract_tool_calls_streaming
    rcls._glimmer_headers = True
    log.warning("[Glimmer] muse_glimmer parsers read bare headers (answer, preamble, tool recipient)")
