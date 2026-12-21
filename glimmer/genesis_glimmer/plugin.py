# SPDX-License-Identifier: Apache-2.0
"""Registers Genesis Glimmer in every vLLM process. Called from vllm._genesis.plugins_arranque."""
from __future__ import annotations

import os

from vllm.logger import init_logger

log = init_logger("vllm.genesis_glimmer")
_done = False

MODEL = "vllm._genesis.glimmer.model:GenesisGlimmerForCausalLM"


def cargar() -> None:
    global _done
    if _done or os.environ.get("GENESIS_GLIMMER", "0").strip() != "1":
        return
    _done = True
    from vllm import ModelRegistry
    for arch in ("MuseGlimmerForConditionalGeneration", "MuseGlimmerForCausalLM"):
        ModelRegistry.register_model(arch, MODEL)
    from .attention import register
    log.warning("[Glimmer] model registered, TRITON_ATTN backend %s", register())
    # PN139 output head: bounded quantization transients, no work on the discarded draft head.
    from .head import install as install_head
    install_head()
    # Final answers written as a bare <|start|>assistant<|message|> message (the served weights).
    from .parser import install as install_parser
    install_parser()
    # PN149 with the native output head: the draft reaches lm_head without the g_final division.
    from .draft import install as install_draft
    install_draft()
    # Draft tree: Genesis's builder and acceptance with Glimmer's KV compaction (tree.py).
    from .tree import instalar
    instalar()

