# SPDX-License-Identifier: Apache-2.0
"""PN139 on Glimmer: bounded load-time memory, identical results.

1. Genesis's cuantizar_int4_grupo quantizes the whole 101,056 x 6,656 head shard at once. Its fp32
   copy, fp32 quotient and two int32 copies peak near 8 GB per GPU, which together with Glimmer's
   replicated 3.1 GiB vision tower leaves no room to load the DFlash2 draft. Every row is
   independent, so the same arithmetic in row chunks gives bit-identical scales and packed weights.
2. vLLM builds the DFlash2 draft with its own lm_head, then deletes it and shares the target's
   (dflash/utils.py). PN139 would quantize that discarded head first. Under the "dflash_head" model
   tag the swap keeps the original method, so the draft head is never quantized.
"""
from __future__ import annotations

import torch

from vllm.logger import init_logger

log = init_logger("vllm.genesis_glimmer")
ROWS = 8192


def quantize_rows(w: torch.Tensor):
    """cuantizar_int4_grupo in row chunks: (qweight [K/8, N] int32 GPTQ, scales [K/G, N])."""
    from vllm._genesis import lm_head_int4 as L
    G = L.G
    n, k = w.shape
    if k % G:
        raise ValueError(f"K={k} is not a multiple of {G}")
    qp = torch.empty((k // 8, n), dtype=torch.int32, device=w.device)
    scales = torch.empty((k // G, n), dtype=w.dtype, device=w.device)
    for a in range(0, n, ROWS):
        b = min(a + ROWS, n)
        wf = w[a:b].float().reshape(b - a, k // G, G)
        esc = wf.abs().amax(dim=2).clamp_min(1e-8) / 7.0
        q = (wf / esc.unsqueeze(2)).round_().clamp_(-8, 7).to(torch.int8) + 8
        qt = q.reshape(b - a, k).to(torch.int32).t().contiguous()
        part = torch.zeros((k // 8, b - a), dtype=torch.int32, device=w.device)
        for i in range(8):
            part |= qt[i::8] << (4 * i)
        qp[:, a:b] = part
        scales[:, a:b] = esc.t().to(w.dtype)
        del wf, esc, q, qt, part
    return qp, scales


def install() -> None:
    from vllm._genesis import lm_head_int4 as L
    if getattr(L, "_glimmer_head", False):
        return
    swap0 = L.maybe_swap

    def maybe_swap(layer, metodo_actual, prefijo: str = ""):
        from vllm.compilation import backends
        if getattr(backends, "model_tag", None) == "dflash_head" and not L.solo_borrador():
            return metodo_actual
        return swap0(layer, metodo_actual, prefijo)

    L.maybe_swap = maybe_swap
    L.cuantizar_int4_grupo = quantize_rows
    L._glimmer_head = True
    log.warning("[Glimmer] PN139: chunked head quantization, discarded DFlash2 head left unquantized")
