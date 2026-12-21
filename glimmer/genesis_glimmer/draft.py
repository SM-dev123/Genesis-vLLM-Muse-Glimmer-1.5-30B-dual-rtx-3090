# SPDX-License-Identifier: Apache-2.0
"""PN149 for a native output head.

Genesis PN149 lets the DFlash2 draft (which keeps its original basis) share a rotated target's embedding
and lm_head: desrotar() un-rotates the shared embedding rows and rotar() maps the draft hidden state into
the basis of a head stored as W diag(g_final) R, dividing by g_final. Glimmer serves the native head W
("cabeza": "nativa", see model.py), so the draft must reach it unchanged: rotar() becomes the identity.
desrotar() is still needed because the embedding table stays rotated.
"""
from __future__ import annotations

from vllm.logger import init_logger

log = init_logger("vllm.genesis_glimmer")


def install() -> None:
    from vllm._genesis import rot_borrador as rb
    if getattr(rb, "_glimmer_native_head", False):
        return
    preparar0, rotar0 = rb.preparar, rb.rotar

    def preparar(modelo, config):
        rc = config.get("genesis_rotacion") if isinstance(config, dict) else getattr(config, "genesis_rotacion", None)
        native = bool(rc) and rc.get("cabeza") == "nativa"
        if native and "inv_g_final" not in rc:
            # Genesis reads inv_g_final unconditionally. The native head never divides by g.
            config = {"genesis_rotacion": dict(rc, inv_g_final=[1.0] * len(rc["signos"]))}
        preparar0(modelo, config)
        modelo._g149_native = native
        if native:
            log.warning("[Glimmer] PN149: draft shares the native lm_head (embedding still un-rotated)")

    def rotar(m, h):
        if getattr(m, "_g149_native", False):
            return h
        return rotar0(m, h)

    rb.preparar, rb.rotar = preparar, rotar
    rb._glimmer_native_head = True
