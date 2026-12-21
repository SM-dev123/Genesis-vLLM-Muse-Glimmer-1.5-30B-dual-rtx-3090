# SPDX-License-Identifier: Apache-2.0
"""Kernel handles and torch custom ops for Genesis Glimmer (SM86, fp16 activations)."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import torch

CUDA = Path(__file__).resolve().parent / "cuda"
WIDTH = 6656
LOCAL_MLP = 9984


@lru_cache(None)
def kernel(source: str, entry: str, warps: int, defs: tuple = ()):
    from vllm._genesis.kernels.ptx_lab import Kernel
    return Kernel(str(CUDA / source), entry, defs=list(defs), warps=warps)


def _rows(x: torch.Tensor, width: int) -> None:
    assert x.dtype == torch.float16 and x.dim() == 2 and x.shape[1] == width and x.is_contiguous(), \
        (x.dtype, tuple(x.shape), x.stride())


@torch.library.custom_op("genesis_glimmer::norm_q8", mutates_args=())
def norm_q8(r: torch.Tensor, factor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Weightless pre-norm (eps 1e-5) and per-token INT8 of the rotated residual."""
    _rows(r, WIDTH)
    q = torch.empty((r.shape[0], WIDTH), dtype=torch.int8, device=r.device)
    s = torch.empty((r.shape[0], 1), dtype=torch.float32, device=r.device)
    if r.shape[0]:
        kernel("glimmer_attn.cu", "gl_norm_q8", 13).lanzar((r.shape[0], 1), [r, q, s, factor])
    return q, s


@norm_q8.register_fake
def _norm_q8_fake(r, factor):
    return r.new_empty((r.shape[0], WIDTH), dtype=torch.int8), r.new_empty((r.shape[0], 1), dtype=torch.float32)


@torch.library.custom_op("genesis_glimmer::silu_q8", mutates_args=())
def silu_q8(gate_up: torch.Tensor, factor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """SiLU(gate) * up, H256 blocks over this rank's 9984 channels, per-token INT8 (Glimmer SK-23)."""
    _rows(gate_up, 2 * LOCAL_MLP)
    q = torch.empty((gate_up.shape[0], LOCAL_MLP), dtype=torch.int8, device=gate_up.device)
    s = torch.empty((gate_up.shape[0], 1), dtype=torch.float32, device=gate_up.device)
    if gate_up.shape[0]:
        kernel("fusions.cu", "gl_silu", 20).lanzar((gate_up.shape[0], 1), [gate_up, q, s, factor])
    return q, s


@silu_q8.register_fake
def _silu_q8_fake(gate_up, factor):
    return (gate_up.new_empty((gate_up.shape[0], LOCAL_MLP), dtype=torch.int8),
            gate_up.new_empty((gate_up.shape[0], 1), dtype=torch.float32))


@torch.library.custom_op("genesis_glimmer::post_q8", mutates_args=())
def post_q8(y: torch.Tensor, r: torch.Tensor, gain: torch.Tensor, signs: torch.Tensor,
            factor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Post-norm (eps 1e-8) with gain in the native basis, signed H512, residual add, then the
    next consumer's pre-norm and per-token INT8 (Glimmer SK-26)."""
    _rows(y, WIDTH)
    _rows(r, WIDTH)
    out = torch.empty_like(r)
    q = torch.empty((r.shape[0], WIDTH), dtype=torch.int8, device=r.device)
    s = torch.empty((r.shape[0], 1), dtype=torch.float32, device=r.device)
    if r.shape[0]:
        kernel("fusions.cu", "gl_post", 13).lanzar((r.shape[0], 1), [y, r, gain, signs, out, q, s, factor])
    return out, q, s


@post_q8.register_fake
def _post_q8_fake(y, r, gain, signs, factor):
    return (torch.empty_like(r), r.new_empty((r.shape[0], WIDTH), dtype=torch.int8),
            r.new_empty((r.shape[0], 1), dtype=torch.float32))

