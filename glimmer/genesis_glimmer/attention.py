# SPDX-License-Identifier: Apache-2.0
"""Genesis Glimmer attention on vLLM's int8_per_token_head pages (one KV head per TP rank).

Registered as the TRITON_ATTN backend (same mechanism as Genesis PN131). Layers configured by the
Genesis Glimmer model get:
  * do_kv_cache_update: one launch per step that applies Glimmer's weightless K norm, RoPE on
    sliding layers, H128 and INT8 with fp16 scales, written in the Genesis page layout
    K[BS][128] | V^T[128][BS] | scales[BS][2] inside the 264 bytes per token vLLM allocates;
  * forward, uniform decode (1..16 tokens per request): Q norm x3.87, RoPE, H128, INT8, then the
    SK-30 integer kernel ported to D=128/GQA16 with tree masks and 2048-token windows;
  * forward, other steps: Q in fp16, pages dequantized in bounded tiles, FlashInfer paged prefill
    with window_left on sliding layers, tiles merged by log-sum-exp.
Every other layer (the DFlash2 drafter) runs the stock Triton backend.
"""
from __future__ import annotations

import ctypes
import os

import torch

from vllm.logger import init_logger
from vllm.v1.attention.backend import AttentionCGSupport, AttentionType
from vllm.v1.attention.backends.triton_attn import (
    TritonAttentionBackend,
    TritonAttentionImpl,
    TritonAttentionMetadataBuilder,
)

from .kernels import kernel
from .tree import buffers as tree_buffers

log = init_logger("vllm.genesis_glimmer")
QD = 128
HEADS = 16
MAX_DECODE = 16
SM_COUNT = 82
SK30_SHARED = 2 * 64 * 144 + 2 * 128 * 80 + 64 * 72 * 2 + 2 * 64 * 4 + 4 * 64 * 4
PREFILL_PAGES = 1024
# FlashInfer split-KV prefill keeps fp32 partial outputs for every planned work slot:
# qo_heads x padded_batch x cta_tile_q x head_dim x 4 bytes. padded_batch is the GPU's CTA budget
# divided by the KV heads per rank. Glimmer has ONE KV head per rank (Qwen had two), so the budget
# doubles: 16 x 144 x 128 x 128 x 4 = 151 MB, above Genesis's 128 MiB. 256 MiB covers the bound.
FI_WORKSPACE = 256 * 1024 * 1024
_warned = set()
# GENESIS_GLIMMER_MIXED_VERIFY=N: the first N mixed steps also run the full prefill path and log the
# largest relative row difference of the decode and prefill parts (diagnostic, slow).
_MIXED_VERIFY = [int(os.environ.get("GENESIS_GLIMMER_MIXED_VERIFY", "0") or 0)]


def _once(tag: str, msg: str, *args) -> None:
    if tag not in _warned:
        _warned.add(tag)
        log.warning(msg, *args)


class GlimmerLayer:
    """Per-layer constants supplied by the Genesis Glimmer model."""

    def __init__(self, rope: bool, window: int, freq: torch.Tensor):
        self.rope = rope
        self.window = window
        self.freq = freq


def _geometry(kv_cache: torch.Tensor):
    if kv_cache.dim() != 4 or kv_cache.dtype != torch.int8:
        raise RuntimeError(f"[Glimmer] unexpected KV layout {tuple(kv_cache.shape)} {kv_cache.dtype}")
    nb, nh, bs, content = kv_cache.shape
    if nh != 1 or content < 2 * QD + 4 or bs % 64:
        raise RuntimeError(f"[Glimmer] KV page {tuple(kv_cache.shape)}: needs 1 head, >=260 B/token, block%64")
    _once("geom", "[Glimmer] KV page shape %s strides %s", tuple(kv_cache.shape), tuple(kv_cache.stride()))
    return bs, kv_cache.stride(0) * kv_cache.element_size()


def _metadata(layer):
    from vllm.forward_context import get_forward_context
    md = get_forward_context().attn_metadata
    if md is None:
        return None
    if isinstance(md, list):
        raise RuntimeError("[Glimmer] micro-batched attention metadata is not supported")
    return md.get(layer.layer_name) if isinstance(md, dict) else md


def write(impl, layer, key, value, kv_cache, slot_mapping):
    n = slot_mapping.shape[0]
    if n == 0 or kv_cache.numel() == 0:
        return None
    md = _metadata(layer)
    if md is None:
        return None
    g = impl.glimmer
    bs, blk = _geometry(kv_cache)
    positions = md.genesis_positions
    slots = slot_mapping if slot_mapping.dtype == torch.int64 else slot_mapping.to(torch.int64)
    assert key.stride(-1) == 1 and value.stride(-1) == 1 and positions.dtype == torch.int64
    ctl, _bits, delta = tree_buffers(key.device)
    kernel("glimmer_attn.cu", "gl_write", 2, (f"-DLOCAL_ROPE={int(g.rope)}",)).lanzar(
        (n, 1), [key, value, key.stride(0), value.stride(0), positions, slots, g.freq, ctl, delta,
                 kv_cache, bs, ctypes.c_int64(blk)])
    return None


def decode(impl, query, kv_cache, md, output, B: int, L: int):
    g = impl.glimmer
    dev = query.device
    bs, blk = _geometry(kv_cache)
    ctl, bits, delta = tree_buffers(dev)
    tiles = (L + 3) // 4
    rows = tiles * 64
    qi = torch.empty((B * rows, QD), dtype=torch.int8, device=dev)
    qs = torch.empty((B * rows,), dtype=torch.float32, device=dev)
    kernel("glimmer_attn.cu", "gl_prepq", HEADS, (f"-DLOCAL_ROPE={int(g.rope)}",)).lanzar(
        (L, B), [query, query.stride(0), md.genesis_positions, g.freq, ctl, delta, L, qi, qs,
                 ctypes.c_uint64(0)])
    lim, base, mask, first = torch.empty((4, B * rows), dtype=torch.int32, device=dev).unbind()
    kernel("glimmer_attn.cu", "gl_rows", 8).lanzar(
        (B, 1), [md.seq_lens, ctl, bits, delta, L, g.window, lim, base, mask, first])
    groups = max(1, min(128, SM_COUNT // (B * tiles)))
    op = torch.empty((groups, B * rows, QD), dtype=torch.float16, device=dev)
    mp = torch.empty((groups, B * rows), dtype=torch.float32, device=dev)
    lp = torch.empty_like(mp)
    defs = (f"-DWINDOW={g.window}", f"-DTILES={tiles}")
    table = md.block_table
    kernel("sk30_glimmer.cu", "sk30_decode", 8, defs).lanzar(
        (groups, B * tiles), [qi, qs, kv_cache, table, table.stride(0), md.seq_lens, lim, base, mask, 1, bs,
                              ctypes.c_int64(blk), first, groups, op, mp, lp], shared=SK30_SHARED)
    kernel("sk30_glimmer.cu", "gl_merge", 4, defs).lanzar((L * HEADS, B), [op, mp, lp, groups, rows, output])
    return output


# ----------------------------- prefill and mixed steps -----------------------------
_fi: dict = {}


def _state(dev):
    st = _fi.get(dev.index)
    if st is None:
        st = _fi[dev.index] = {"ws": torch.empty(FI_WORKSPACE, dtype=torch.uint8, device=dev),
                               "buf": None, "wrappers": {}, "plans": {}}
    return st


def _wrapper(st, window, i):
    import flashinfer
    lst = st["wrappers"].setdefault(window, [])
    while len(lst) <= i:
        lst.append(flashinfer.BatchPrefillWithPagedKVCacheWrapper(st["ws"], "NHD"))
    return lst[i]


def _buffer(st, dev, bs, pages):
    per = 2 * bs * QD
    if st["buf"] is None or st["buf"].numel() < pages * per:
        st["buf"] = torch.empty(max(pages, PREFILL_PAGES) * per, dtype=torch.float16, device=dev)
    n = st["buf"].numel() // per
    return st["buf"][: n * per].view(n, 2, bs, 1, QD)


def reserve(dev, block_size: int) -> int:
    """Create the prefill workspace and buffer inside vLLM's memory profile."""
    before = torch.cuda.memory_allocated(dev)
    st = _state(dev)
    _buffer(st, dev, block_size, PREFILL_PAGES)
    tree_buffers(dev)
    return torch.cuda.memory_allocated(dev) - before


def _tiles(md, B, bs, window, cap, dev):
    """List of (plan args, page ids, q0, q1, role). Requests that fit share one plan; a long global
    history is split into non-causal tiles plus a causal final tile, merged by log-sum-exp."""
    seq = md.seq_lens[:B].cpu().to(torch.int64)
    qsl = md.genesis_qsl_cpu[: B + 1].to(torch.int64)
    qlen = qsl[1:] - qsl[:-1]
    ctx = seq - qlen
    p1 = (seq + bs - 1) // bs
    first_key = (ctx - (window - 1)).clamp(min=0) if window else torch.zeros_like(seq)
    p0 = torch.minimum(first_key // bs, p1)
    table = md.block_table[:B].cpu().to(torch.int64)
    out = []
    left = window - 1 if window else -1

    def plan(qo, kvi, last, causal):
        return ((qo, kvi, torch.arange(int(kvi[-1]), dtype=torch.int32), last, HEADS, 1, QD, bs),
                dict(causal=causal, pos_encoding_mode="NONE", window_left=left if causal else -1,
                     sm_scale=QD ** -0.5, q_data_type=torch.float16, kv_data_type=torch.float16))

    def group(r0, r1):
        npag = (p1[r0:r1] - p0[r0:r1]).clamp(min=0)
        ids = torch.cat([table[r, int(p0[r]):int(p1[r])] for r in range(r0, r1)])
        kvi = torch.zeros(r1 - r0 + 1, dtype=torch.int32)
        kvi[1:] = torch.cumsum(npag, 0).to(torch.int32)
        last = (seq[r0:r1] - (p1[r0:r1] - 1) * bs).to(torch.int32)
        qo = (qsl[r0:r1 + 1] - qsl[r0]).to(torch.int32)
        out.append((plan(qo, kvi, last, True), ids.to(dev), int(qsl[r0]), int(qsl[r1]), "solo"))

    def long_request(r):
        n, q0, q1 = int(p1[r]), int(qsl[r]), int(qsl[r + 1])
        ini = max(0, min(int(ctx[r]) // bs, n - cap))
        cuts = [(a, min(a + cap, ini), False) for a in range(0, ini, cap)] + [(ini, n, True)]
        qo = torch.tensor([0, q1 - q0], dtype=torch.int32)
        for j, (a, b, causal) in enumerate(cuts):
            last = int(seq[r]) - (n - 1) * bs if causal else bs
            pl = plan(qo, torch.tensor([0, b - a], dtype=torch.int32), torch.tensor([last], dtype=torch.int32), causal)
            role = "solo" if len(cuts) == 1 else "last" if j == len(cuts) - 1 else "first" if j == 0 else "next"
            out.append((pl, table[r, a:b].to(dev), q0, q1, role))

    r = 0
    while r < B:
        if int(p1[r] - p0[r]) > cap:
            long_request(r)
            r += 1
            continue
        r1, total = r, 0
        while r1 < B and int(p1[r1] - p0[r1]) <= cap and total + int(p1[r1] - p0[r1]) <= cap:
            total += int(p1[r1] - p0[r1])
            r1 += 1
        group(r, r1)
        r = r1
    return out


def prefill(impl, layer, query, kv_cache, md, output):
    from flashinfer import merge_state_in_place
    g = impl.glimmer
    dev = query.device
    nact = md.num_actual_tokens
    bs, blk = _geometry(kv_cache)
    B = md.genesis_qsl_cpu.shape[0] - 1
    st = _state(dev)
    buf = _buffer(st, dev, bs, PREFILL_PAGES)
    ctl, _bits, delta = tree_buffers(dev)
    q16 = torch.empty((nact, HEADS, QD), dtype=torch.float16, device=dev)
    kernel("glimmer_attn.cu", "gl_prepq", HEADS, (f"-DLOCAL_ROPE={int(g.rope)}", "-DPREFILL=1")).lanzar(
        (nact, 1), [query, query.stride(0), md.genesis_positions, g.freq, ctl, delta, nact,
                    ctypes.c_uint64(0), ctypes.c_uint64(0), q16])
    key = (getattr(md, "genesis_key", None) or id(md), nact, int(md.max_seq_len), g.window,
           tuple(md.genesis_qsl_cpu.tolist()))
    plans = st["plans"]
    entry = plans.get(g.window)
    if entry is None or entry[0] != key:
        tiles = _tiles(md, B, bs, g.window, buf.shape[0], dev)
        for j, (pl, *_rest) in enumerate(tiles):
            _wrapper(st, g.window, j).plan(*pl[0], **pl[1], non_blocking=False)
        plans[g.window] = entry = (key, tiles)
    out = output[:nact].view(nact, HEADS, QD)
    acc = None
    dq = kernel("glimmer_attn.cu", "gl_dequant", 4)
    for j, (_pl, ids, q0, q1, role) in enumerate(entry[1]):
        kv = buf[: ids.shape[0]]
        if ids.shape[0]:
            dq.lanzar((ids.shape[0], bs), [kv_cache, ids, bs, ctypes.c_int64(blk), kv])
        w = _wrapper(st, g.window, j)
        if role == "solo":
            out[q0:q1].copy_(w.run(q16[q0:q1], kv).view(q1 - q0, HEADS, QD))
            continue
        o, lse = w.run(q16[q0:q1], kv, return_lse=True)
        if role == "first":
            acc = (o, lse)
        else:
            merge_state_in_place(acc[0], acc[1], o, lse)
        if role == "last":
            out[q0:q1].copy_(acc[0].view(q1 - q0, HEADS, QD))
            acc = None
    return output


def forward(impl, layer, query, kv_cache, md, output):
    qsl = md.genesis_qsl_cpu
    B = qsl.shape[0] - 1
    qlen = qsl[1:] - qsl[:-1]
    if B > 0:
        L = int(qlen.max())
        if 1 <= L <= MAX_DECODE and int(qlen.min()) == L:
            _once("decode", "[Glimmer] integer SK-30 decode active")
            return decode(impl, query, kv_cache, md, output, B, L)
        if B > 1 and _mixed(impl, layer, query, kv_cache, md, output, qsl, qlen, B):
            return output
    _once("prefill", "[Glimmer] dequantized FlashInfer prefill active")
    return prefill(impl, layer, query, kv_cache, md, output)


class _Sub:
    """A view of the attention metadata for a range of requests. Other fields come from the original."""

    def __init__(self, md, **kw):
        self._md = md
        self.__dict__.update(kw)

    def __getattr__(self, name):
        return getattr(self._md, name)


def _mixed(impl, layer, query, kv_cache, md, output, qsl, qlen, B) -> bool:
    """Genesis PN131 mixed steps. vLLM puts decodes first: the uniform prefix (same L tokens per
    request) runs through integer SK-30 on the INT8 pages, and only the remaining prefill requests
    are dequantized for FlashInfer, with their own pages."""
    L = int(qlen[0])
    if not 1 <= L <= MAX_DECODE:
        return False
    nd = 0
    while nd < B and int(qlen[nd]) == L:
        nd += 1
    if nd == 0 or nd == B:
        return False
    nt = nd * L
    if int(qsl[nd]) != nt:
        return False
    nact = int(md.num_actual_tokens)
    dec = _Sub(md, seq_lens=md.seq_lens[:nd], block_table=md.block_table[:nd],
               genesis_positions=md.genesis_positions[:nt])
    pre = _Sub(md, seq_lens=md.seq_lens[nd:B], block_table=md.block_table[nd:B],
               genesis_qsl_cpu=qsl[nd:] - nt, num_actual_tokens=nact - nt,
               genesis_positions=md.genesis_positions[nt:], genesis_key=(id(md), "mixed", nd))
    decode(impl, query[:nt], kv_cache, dec, output[:nt], nd, L)
    prefill(impl, layer, query[nt:], kv_cache, pre, output[nt:])
    _once("mixed", "[Glimmer] mixed step split: %d requests by SK-30 (L=%d) and %d by prefill", nd, L, B - nd)
    if _MIXED_VERIFY[0] > 0 and int(md.max_seq_len) >= 1024:
        _MIXED_VERIFY[0] -= 1
        ref = torch.zeros_like(output)
        prefill(impl, layer, query, kv_cache, md, ref)

        def rel(a, b):
            a, b = a.float().reshape(a.shape[0], -1), b.float().reshape(b.shape[0], -1)
            return float(((a - b).norm(dim=-1) / b.norm(dim=-1).clamp_min(1e-6)).max())
        log.warning("[Glimmer] mixed verify %s: decode %dx%d rel %.2e, prefill %d tokens rel %.2e",
                    getattr(layer, "layer_name", "?"), nd, L, rel(output[:nt], ref[:nt]), nact - nt,
                    rel(output[nt:nact], ref[nt:nact]))
    return True


class BuilderGlimmer(TritonAttentionMetadataBuilder):
    @classmethod
    def get_cudagraph_support(cls, vllm_config, kv_cache_spec):
        if getattr(vllm_config.cache_config, "cache_dtype", "") == "int8_per_token_head":
            return AttentionCGSupport.UNIFORM_BATCH
        return super().get_cudagraph_support(vllm_config, kv_cache_spec)

    def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
        m = super().build(common_prefix_len, common_attn_metadata, fast_build)
        m.genesis_qsl_cpu = common_attn_metadata.query_start_loc_cpu
        m.genesis_positions = common_attn_metadata.positions
        return m


class ImplGlimmer(TritonAttentionImpl):
    glimmer: GlimmerLayer | None = None

    def forward(self, layer, query, key, value, kv_cache, attn_metadata, output,
                output_scale=None, output_block_scale=None):
        if self.glimmer is not None:
            if attn_metadata is None:
                # vLLM's memory profile: create the prefill buffers now so the KV cache is sized
                # around them, then let the parent take its early exit.
                if not getattr(ImplGlimmer, "_reserved", False):
                    ImplGlimmer._reserved = True
                    n = reserve(query.device, getattr(layer, "kv_cache_block_size", 128))
                    log.warning("[Glimmer] prefill buffers reserved: %.1f MiB", n / 2 ** 20)
            else:
                assert not attn_metadata.use_cascade
                return forward(self, layer, query, kv_cache, attn_metadata, output)
        return super().forward(layer, query, key, value, kv_cache, attn_metadata, output,
                               output_scale, output_block_scale)

    def do_kv_cache_update(self, layer, key, value, kv_cache, slot_mapping):
        if self.glimmer is not None:
            if self.attn_type in (AttentionType.ENCODER_ONLY, AttentionType.ENCODER):
                return None
            return write(self, layer, key, value, kv_cache, slot_mapping)
        return super().do_kv_cache_update(layer, key, value, kv_cache, slot_mapping)


class BackendGlimmer(TritonAttentionBackend):
    @staticmethod
    def get_name() -> str:
        return "TRITON_ATTN"

    @staticmethod
    def get_impl_cls():
        return ImplGlimmer

    @staticmethod
    def get_builder_cls():
        return BuilderGlimmer


def register() -> str:
    from vllm.v1.attention.backends.registry import AttentionBackendEnum, register_backend
    path = f"{BackendGlimmer.__module__}.{BackendGlimmer.__qualname__}"
    register_backend(AttentionBackendEnum.TRITON_ATTN, path)
    return path

