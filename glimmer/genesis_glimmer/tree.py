# SPDX-License-Identifier: Apache-2.0
"""Genesis draft tree (GENESIS_ENABLE_ARBOL=1) on Glimmer.

vllm._genesis.arbol_runner supplies everything that does not depend on the target model: the
DFlash2 tree builder in the draft graph (its hooks 1 and 2), the per-slot tree state E, and path
acceptance (hook 4, including the seeded noise at base + depth that PN153 shares). Genesis wires
the rest through Qwen's GDN tape and the hybrid model state. Glimmer has no recurrent state, so this
module supplies hooks 3 and 5 for the default model state:

  3. DefaultModelState.prepare_inputs: one kernel writes each verified row's ancestor bits (bit i
     is node i, the anchor included, as Glimmer's SK-30 port reads them) and its depth offset into
     the buffers read by gl_rows, gl_prepq and gl_write, then switches the device flag on. KV slots
     stay at base + index. RoPE and the sliding-window bound use base + depth.
  5. GPUModelRunner.sample: after acceptance, one kernel compacts the target hidden state, the
     DFlash2 taps and the INT8 KV of all 52 target layers. Each layer uses the slot mapping of its
     own KV cache group (one global group and three sliding groups). The flag then goes off, so the
     drafter and later chain steps see causal attention.

When a step is not a uniform tree step, the target runs causally. Genesis's acceptance then only
accepts the first preorder run, which is the greedy chain, so the step degrades to a chain.
"""
from __future__ import annotations

import os

import torch

from vllm.logger import init_logger
from vllm.triton_utils import tl, triton

log = init_logger("vllm.genesis_glimmer")
CAP = 4096          # rows of the tree buffers (requests x verified tokens)


class _G:
    ctl = None      # int32 [4]: on, T, rows
    bits = None     # int32 [CAP]
    delta = None    # int32 [CAP]
    layers = None   # [(name, kv)] target Glimmer layers
    geom = None     # (block size, block bytes)
    kv_ptrs = None
    tables: dict = {}
    hidden: dict = {}


G = _G()


def buffers(dev):
    """Tree buffers read by the attention kernels. Allocated once, before CUDA graph capture."""
    if G.ctl is None:
        G.ctl = torch.zeros(4, dtype=torch.int32, device=dev)
        G.bits = torch.zeros(CAP, dtype=torch.int32, device=dev)
        G.delta = torch.zeros(CAP, dtype=torch.int32, device=dev)
    return G.ctl, G.bits, G.delta


@triton.jit
def _k_prep(idx_map, bits_v, s_bv, delta_v, s_dv, extra, bits, delta, ctl, R,
            T: tl.constexpr, BT: tl.constexpr):
    r = tl.program_id(0)
    ri = tl.load(idx_map + r).to(tl.int64)
    ri = tl.where(ri < 0, extra, ri)
    at = tl.arange(0, BT)
    m = at < T
    b = tl.load(bits_v + ri * s_bv + at, mask=m, other=0)
    d = tl.load(delta_v + ri * s_dv + at, mask=m, other=0)
    tl.store(bits + r * T + at, (b << 1) | 1, mask=m)
    tl.store(delta + r * T + at, d.to(tl.int32), mask=m)
    if r == 0:
        tl.store(ctl + 0, 1)
        tl.store(ctl + 1, T)
        tl.store(ctl + 2, R * T)


@triton.jit
def _k_compact(cam, s_cam, nacc, hid_ptrs, hid_strides, N_H, kv_ptrs, sm_ptrs, BLK,
               T: tl.constexpr, D: tl.constexpr, BS: tl.constexpr, BD: tl.constexpr):
    # The accepted node cam[r, j] moves to place j + 1. Sources grow strictly with j and are
    # always ahead of every earlier destination, so copying in order never reads a moved row.
    r = tl.program_id(0)
    lay = tl.program_id(1)
    nj = tl.load(nacc + r).to(tl.int64) - 1
    if nj > 0:
        if lay < N_H:
            base = tl.load(hid_ptrs + lay).to(tl.pointer_type(tl.float16))
            st = tl.load(hid_strides + lay)
            for j in range(0, nj):
                s = tl.load(cam + r * s_cam + j).to(tl.int64)
                d = j + 1
                if s != d:
                    for c in range(0, D, BD):
                        o = c + tl.arange(0, BD)
                        mo = o < D
                        v = tl.load(base + (r * T + s) * st + o, mask=mo)
                        tl.store(base + (r * T + d) * st + o, v, mask=mo)
        else:
            raw = tl.load(kv_ptrs + (lay - N_H)).to(tl.pointer_type(tl.int8))
            sm = tl.load(sm_ptrs + (lay - N_H)).to(tl.pointer_type(tl.int64))
            ok = tl.arange(0, 128)
            for j in range(0, nj):
                sj = tl.load(cam + r * s_cam + j).to(tl.int64)
                s = tl.load(sm + r * T + sj)
                d = tl.load(sm + r * T + j + 1)
                if (s != d) & (s >= 0) & (d >= 0):
                    ps = raw + (s // BS) * BLK
                    pd = raw + (d // BS) * BLK
                    os_ = s % BS
                    od_ = d % BS
                    # K[BS][128] | V^T[128][BS] | fp16 scales [BS][2]
                    tl.store(pd + od_ * 128 + ok, tl.load(ps + os_ * 128 + ok))
                    tl.store(pd + BS * 128 + ok * BS + od_, tl.load(ps + BS * 128 + ok * BS + os_))
                    sc_s = (ps + BS * 256 + os_ * 4).to(tl.pointer_type(tl.int32))
                    sc_d = (pd + BS * 256 + od_ * 4).to(tl.pointer_type(tl.int32))
                    tl.store(sc_d, tl.load(sc_s))


def _target_layers(runner):
    if G.layers is not None:
        return G.layers
    ctx = runner.vllm_config.compilation_config.static_forward_context
    layers, geom = [], None
    for group in runner.kv_cache_config.kv_cache_groups:
        for name in group.layer_names:
            layer = ctx.get(name)
            if getattr(getattr(layer, "impl", None), "glimmer", None) is None:
                continue
            kv = layer.kv_cache
            kv = kv[0] if isinstance(kv, (list, tuple)) else kv
            if kv.dim() != 4 or kv.dtype != torch.int8 or kv.shape[1] != 1:
                raise RuntimeError(f"[Glimmer tree] unexpected KV {tuple(kv.shape)} {kv.dtype} in {name}")
            g = (int(kv.shape[2]), int(kv.stride(0) * kv.element_size()))
            if geom not in (None, g):
                raise RuntimeError(f"[Glimmer tree] mixed KV geometry {geom} and {g}")
            geom = g
            layers.append((name, kv))
    if len(layers) != runner.model_config.hf_text_config.num_hidden_layers:
        raise RuntimeError(f"[Glimmer tree] found {len(layers)} target attention layers")
    G.layers, G.geom = layers, geom
    G.kv_ptrs = torch.tensor([kv.data_ptr() for _, kv in layers], dtype=torch.int64,
                             device=layers[0][1].device)
    log.warning("[Glimmer tree] KV compaction over %d target layers, block %d, %d bytes per block",
                len(layers), geom[0], geom[1])
    return layers


def _pinned(cache: dict, key: tuple, dev):
    ent = cache.get(key)
    if ent is None:
        host = torch.tensor(key, dtype=torch.int64).pin_memory()
        ent = cache[key] = (host.to(dev, non_blocking=True), host)
    return ent[0]


def _compact(runner, hidden_states, input_batch) -> None:
    from vllm._genesis import arbol_runner as ar
    E = ar.E
    R, T = int(input_batch.num_reqs), E.T
    slots = E.slots_por_capa
    if not slots:
        raise RuntimeError("[Glimmer tree] slot mappings of the verified step are missing")
    layers = _target_layers(runner)
    dev = hidden_states.device
    sm_ptrs = _pinned(G.tables, tuple(slots[name].data_ptr() for name, _ in layers), dev)
    hidden = [hidden_states] + [h for h in (E.aux or ()) if h.shape[0] == hidden_states.shape[0]]
    for h in hidden:
        if h.dtype != torch.float16 or h.stride(-1) != 1 or h.shape[1] != hidden_states.shape[1]:
            raise RuntimeError(f"[Glimmer tree] hidden state {tuple(h.shape)} {h.dtype} {h.stride()}")
    key = tuple(h.data_ptr() for h in hidden) + tuple(h.stride(0) for h in hidden)
    hp = _pinned(G.hidden, key, dev)
    n = len(hidden)
    _k_compact[(R, n + len(layers))](
        E.camino, E.camino.stride(0), E.nacc, hp[:n], hp[n:], n, G.kv_ptrs, sm_ptrs, G.geom[1],
        T=T, D=hidden_states.shape[1], BS=G.geom[0], BD=1024, num_warps=4)


def _before_forward(runner, input_batch) -> None:
    """Hook 3. Genesis's _antes_del_forward without the GDN tape and M-RoPE buffers."""
    from vllm._genesis import arbol_runner as ar
    E = ar.E
    E.uniforme, E.camino, E.nacc = False, None, None
    R, T = int(input_batch.num_reqs), E.T
    if R == 0 or not E.listo or G.ctl is None:
        return
    nst = input_batch.num_scheduled_tokens[:R]
    try:
        tnp = runner.sampler.sampling_states.temperature.np[input_batch.idx_mapping_np[:R]]
        E.hay_temp = bool((tnp > 0).any())
    except Exception:  # noqa: BLE001
        E.hay_temp = True
    has_prefill = getattr(input_batch, "has_prefill", False)
    if not has_prefill and getattr(input_batch, "is_prefilling_np", None) is not None:
        has_prefill = bool(input_batch.is_prefilling_np[:R].any())
    cu = getattr(input_batch, "cu_num_logits_np", None)
    logits_ok = (cu is not None and cu.shape[0] > R and int(cu[R]) == R * T
                 and bool((cu[1:R + 1] - cu[:R] == T).all()))
    ndp = getattr(input_batch, "num_draft_tokens_per_req", None)
    draft_ok = (ndp is None) or bool((ndp[:R] == E.K).all())
    shape = bool((nst == T).all()) and not has_prefill and logits_ok and draft_ok
    pen = shape and ar._hay_penalidades(runner, input_batch.idx_mapping_np[:R])
    uniform = shape and not pen and R * T <= CAP
    E.pasos += 1
    n_dec = int((nst == T).sum())
    if uniform:
        ar._contar("arbol", n_dec)
    elif pen:
        ar._contar("penalidades", n_dec)
    elif has_prefill or bool((nst > T).any()):
        ar._contar("con_prefill", n_dec)
    elif bool((nst <= 1).all()):
        ar._contar("sin_borradores", 0)
    elif not shape:
        ar._contar("truncado", n_dec)
    else:
        ar._contar("otro", n_dec)
    if not uniform:
        return
    E.pasos_arbol += 1
    _k_prep[(R,)](input_batch.idx_mapping, E.bits_v, E.bits_v.stride(0), E.delta_v,
                  E.delta_v.stride(0), E.bits_v.shape[0] - 1, G.bits, G.delta, G.ctl, R,
                  T=T, BT=triton.next_power_of_2(T), num_warps=1)
    E.uniforme = True


def _wrap_runner() -> None:
    from vllm._genesis import arbol_runner as ar
    from vllm._genesis import logits_rango
    from vllm.v1.worker.gpu import model_runner as mr
    from vllm.v1.worker.gpu.model_states import default as dm
    from vllm.v1.worker.gpu.spec_decode import rejection_sampler as rs
    E = ar.E
    cls = mr.GPUModelRunner
    if getattr(cls, "_genesis_arbol", False):
        raise RuntimeError("[Glimmer tree] the model runner is already wrapped by another tree")
    ar._rejection0 = rs.rejection_sample
    rs.rejection_sample = ar._rejection_sample
    sample0, tokens0, exec0 = cls.sample, cls.sample_tokens, cls.execute_model

    def execute_model(self, *a, **kw):
        ms = getattr(self, "model_state", None)
        if ms is not None:
            ms._genesis_runner = self
        return exec0(self, *a, **kw)

    def sample_tokens(self, grammar_output):
        st = self.execute_model_state
        if st is not None:
            E.aux = st.aux_hidden_states
            E.slots_por_capa = st.slot_mappings_by_layer
        try:
            return tokens0(self, grammar_output)
        finally:
            E.aux = None
            E.slots_por_capa = None

    def sample(self, hidden_states, input_batch, grammar_output):
        out = sample0(self, hidden_states, input_batch, grammar_output)
        if E.listo and E.uniforme:
            if E.camino is not None:
                _compact(self, hidden_states, input_batch)
            G.ctl[:1].zero_()
            if E.pasos and E.pasos % 2000 == 0:
                log.warning("[Glimmer tree] %d steps, %d as trees", E.pasos, E.pasos_arbol)
        return out

    cls.sample, cls.sample_tokens, cls.execute_model = sample, sample_tokens, execute_model
    cls._genesis_arbol = True
    logits_rango.instalar(cls)      # PN153 above the tree wrapper, as in Genesis

    msc = dm.DefaultModelState
    prep0 = msc.prepare_inputs

    def prepare_inputs(self, input_batch, req_states):
        out = prep0(self, input_batch, req_states)
        _before_forward(getattr(self, "_genesis_runner", None), input_batch)
        return out

    msc.prepare_inputs = prepare_inputs


def instalar() -> None:
    from vllm._genesis import arbol_runner as ar
    if not ar.ACTIVO:
        return
    if os.environ.get("GENESIS_ENABLE_PN122_GDN_CINTA", "0") == "1":
        raise RuntimeError("[Glimmer tree] PN122 belongs to Qwen's GDN tree: leave it off")
    ar._envolver_borrador()
    _wrap_runner()
    log.warning("[Glimmer tree] hooks installed: DFlash2 tree, default model state, runner v2")
