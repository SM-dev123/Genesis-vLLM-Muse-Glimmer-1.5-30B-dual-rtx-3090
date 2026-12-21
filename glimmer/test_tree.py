"""Draft tree on the vLLM path kernels: gl_write, gl_prepq, gl_rows, SK-30, Glimmer tree prep
and compaction. Each request has its own tree. Run inside the vLLM image with deploy/_genesis."""
import ctypes
from types import SimpleNamespace

import torch

from vllm._genesis.glimmer import attention as GA
from vllm._genesis.glimmer import tree as GT
from vllm._genesis.glimmer.kernels import kernel
from weights import h, norm
from smoke import error

BS = 128
T = 9
TREES = ([-1, 0, 1, 2, 3, 4, 5, 6, 7], [-1, 0, 0, 1, 1, 2, 2, 5, 5], [-1, 0, 1, 2, 0, 4, 5, 0, 7])
PATHS = ([1, 2, 3], [2, 5, 8], [4, 5, 6])


def shape(parents):
    depth, gbits, anc = [], [], []
    for i, p in enumerate(parents):
        depth.append(0 if i == 0 else depth[p] + 1)
        gbits.append(0 if i == 0 else gbits[p] | (1 << (i - 1)))
        anc.append({i} if i == 0 else anc[p] | {i})
    return depth, gbits, anc


def entry(raw, s):
    """Raw K row, V column and fp16 scale pair of one slot in the Glimmer page layout."""
    blk, off = int(s) // BS, int(s) % BS
    flat = raw[blk].view(-1)
    return (flat[off * 128:(off + 1) * 128], flat[BS * 128 + off::BS][:128],
            flat[BS * 256 + off * 4:BS * 256 + off * 4 + 4])


def stored(raw, slot_list):
    """Dequantized K and V exactly as the kernels read them."""
    s = torch.as_tensor(slot_list, device=raw.device, dtype=torch.int64)
    flat = raw.view(raw.shape[0], -1)
    blk, off = (s // BS)[:, None], (s % BS)[:, None]
    d = torch.arange(128, device=raw.device)[None]
    k8 = flat[blk, off * 128 + d]
    v8 = flat[blk, BS * 128 + d * BS + off]
    sc = flat[blk, BS * 256 + off * 4 + torch.arange(4, device=raw.device)[None]]
    sc = sc.contiguous().view(torch.half).float()
    return k8.float() * sc[:, :1], v8.float() * sc[:, 1:]


def q8_rows(x):
    """gl_prepq's per-row INT8 with an fp16 scale."""
    s = (x.abs().amax(-1, keepdim=True) / 127).clamp_min(2 ** -24).half().float()
    return (x / s).round().clamp(-127, 127) * s


def rope(x, pos, freq):
    """NEOX RoPE with the kernel's (and vLLM's) fp32 inverse frequencies."""
    angles = pos.float()[:, None, None] * freq
    a, b = x.chunk(2, -1)
    c, s = angles.cos(), angles.sin()
    return torch.cat((a * c - b * s, b * c + a * s), dim=-1)


def case(prefixes, window, dev):
    B = len(prefixes)
    freq = 1.0 / (500000.0 ** (torch.arange(0, 128, 2, dtype=torch.float, device=dev) / 128))
    blocks = [(p + T + BS - 1) // BS for p in prefixes]
    width = max(blocks)
    perm = torch.randperm(sum(blocks) + 3, device=dev, dtype=torch.int32)
    table = torch.zeros((B, width), dtype=torch.int32, device=dev)
    o = 0
    for b, n in enumerate(blocks):
        table[b, :n] = perm[o:o + n]
        o += n
    pool = torch.zeros((perm.numel(), 1, BS, 264), dtype=torch.int8, device=dev)
    shapes = [shape(TREES[b]) for b in range(B)]

    def slot(b, i):
        return int(table[b, i // BS]) * BS + i % BS

    # Rows: the B*T tree tokens first (their RoPE uses ctl/delta), then every history token.
    pos, slots, delta = [], [], []
    for b, p in enumerate(prefixes):
        for t in range(T):
            pos.append(p + t)
            slots.append(slot(b, p + t))
            delta.append(shapes[b][0][t] - t)
    for b, p in enumerate(prefixes):
        for i in range(p):
            pos.append(i)
            slots.append(slot(b, i))
    rows = len(pos)
    k = torch.randn(rows, 128, device=dev, dtype=torch.half)
    v = torch.randn(rows, 128, device=dev, dtype=torch.half)
    q = torch.randn(B * T, 16 * 128, device=dev, dtype=torch.half)
    pos_t = torch.tensor(pos, dtype=torch.int64, device=dev)
    slot_t = torch.tensor(slots, dtype=torch.int64, device=dev)
    ctl, bits, dl = GT.buffers(dev)
    # Tree state as Genesis's propose() leaves it: per-slot bits without the anchor, delta int64.
    bits_v = torch.zeros((B + 1, T), dtype=torch.int32, device=dev)
    delta_v = torch.zeros((B + 1, T), dtype=torch.int64, device=dev)
    for b in range(B):
        bits_v[b] = torch.tensor(shapes[b][1], dtype=torch.int32)
        delta_v[b] = torch.tensor([shapes[b][0][t] - t for t in range(T)])
    idx = torch.arange(B, dtype=torch.int32, device=dev)
    GT._k_prep[(B,)](idx, bits_v, bits_v.stride(0), delta_v, delta_v.stride(0), B, bits, dl, ctl, B,
                     T=T, BT=16, num_warps=1)
    assert ctl.tolist()[:3] == [1, T, B * T], ctl.tolist()
    assert dl[:B * T].tolist() == delta
    blk = pool.stride(0)
    kernel("glimmer_attn.cu", "gl_write", 2, (f"-DLOCAL_ROPE={int(bool(window))}",)).lanzar(
        (rows, 1), [k, v, k.stride(0), v.stride(0), pos_t, slot_t, freq, ctl, dl, pool, BS,
                    ctypes.c_int64(blk)])
    impl = SimpleNamespace(glimmer=GA.GlimmerLayer(bool(window), window, freq))
    md = SimpleNamespace(genesis_positions=pos_t[:B * T].contiguous(),
                         seq_lens=torch.tensor([p + T for p in prefixes], dtype=torch.int32, device=dev),
                         block_table=table)
    out = torch.empty((B * T, 16 * 128), dtype=torch.half, device=dev)
    GA.decode(impl, q, pool, md, out, B, T)
    # Reference in fp32 from the unquantized inputs.
    kf = norm(k.float())
    qf = norm(q.float().view(B * T, 16, 128)) * 3.87
    rope_pos = pos_t.clone()
    rope_pos[:B * T] += torch.tensor(delta, device=dev)
    if window:
        kf = rope(kf.unsqueeze(1), rope_pos, freq).squeeze(1)
        qf = rope(qf, rope_pos[:B * T], freq)
    kf, qf = h(kf, 128), h(qf, 128)
    qs = q8_rows(qf)
    hist0 = B * T
    worst, worst_fp32 = 0.0, 0.0
    per_request = []
    for b, p in enumerate(prefixes):
        depth, _gb, anc = shapes[b]
        hb = hist0 + sum(prefixes[:b])
        hist_slots = [slot(b, i) for i in range(p)]
        node_slots = [slot(b, p + s) for s in range(T)]
        k_hist, v_hist = stored(pool, hist_slots) if p else (None, None)
        k_node, v_node = stored(pool, node_slots)
        for t in range(T):
            lo = max(0, p + depth[t] + 1 - window) if window else 0
            ids = list(range(hb + lo, hb + p)) + [b * T + s for s in sorted(anc[t])]
            ii = torch.tensor(ids, device=dev)
            w = (qf[b * T + t] @ kf[ii].T / 128 ** 0.5).softmax(-1)
            ref = w @ v.float()[ii]
            worst_fp32 = max(worst_fp32, error(out[b * T + t].view(16, 128), ref, 0.06))
            nodes = sorted(anc[t])
            kk = k_node[nodes] if lo >= p else torch.cat([k_hist[lo:], k_node[nodes]])
            vv = v_node[nodes] if lo >= p else torch.cat([v_hist[lo:], v_node[nodes]])
            w = (qs[b * T + t] @ kk.T / 128 ** 0.5).softmax(-1)
            e = error(out[b * T + t].view(16, 128), w @ vv, 0.05)
            worst = max(worst, e)
            per_request.append((b, t, e))
    bad = [x for x in per_request if x[2] > 0.002]
    if bad:
        print("rows above 0.002:", bad[:12], flush=True)
    assert worst < 0.006, worst
    # A chain request must give identical bits with the flag off (same graph, chain defaults).
    tree_out = out.clone()
    ctl[0] = 0
    GA.decode(impl, q, pool, md, out, B, T)
    same_chain = torch.equal(out[:T], tree_out[:T])
    assert same_chain, "chain request changed between tree and chain metadata"
    return pool, table, prefixes, slot, (worst, worst_fp32)


def compact(dev):
    torch.manual_seed(5)
    pool, table, prefixes, slot, _ = case([700, 2047, 4100], 2048, dev)
    B = len(prefixes)
    pool2 = pool.clone()
    sm = torch.tensor([slot(b, p + t) for b, p in enumerate(prefixes) for t in range(T)],
                      dtype=torch.int64, device=dev)
    # Second layer: same content under a shifted page table, i.e. a different KV group.
    perm = torch.randperm(pool.shape[0], device=dev)
    pool2 = pool[perm.argsort()].clone()
    sm2 = (perm[(sm // BS)] * BS + sm % BS).to(torch.int64)
    hid = [torch.randn(B * T, 6656, device=dev, dtype=torch.half) for _ in range(3)]
    old_h = [x.clone() for x in hid]
    old = [pool.clone(), pool2.clone()]
    cam = torch.zeros((B, T - 1), dtype=torch.int64, device=dev)
    for b, pth in enumerate(PATHS):
        cam[b, :len(pth)] = torch.tensor(pth)
    nacc = torch.tensor([len(pth) + 1 for pth in PATHS], dtype=torch.int64, device=dev)
    hp = torch.tensor([x.data_ptr() for x in hid] + [x.stride(0) for x in hid], dtype=torch.int64, device=dev)
    kvp = torch.tensor([pool.data_ptr(), pool2.data_ptr()], dtype=torch.int64, device=dev)
    smp = torch.tensor([sm.data_ptr(), sm2.data_ptr()], dtype=torch.int64, device=dev)
    GT._k_compact[(B, 3 + 2)](cam, cam.stride(0), nacc, hp[:3], hp[3:], 3, kvp, smp, pool.stride(0),
                              T=T, D=6656, BS=BS, BD=1024, num_warps=4)
    torch.cuda.synchronize()

    for b, pth in enumerate(PATHS):
        for j, s in enumerate(pth):
            d = j + 1
            for x, y in zip(hid, old_h):
                assert torch.equal(x[b * T + d], y[b * T + s])
            for raw, ref, m in ((pool, old[0], sm), (pool2, old[1], sm2)):
                for a, c in zip(entry(raw, m[b * T + d]), entry(ref, m[b * T + s])):
                    assert torch.equal(a, c)
    print("compaction ok: 3 hidden buffers, 2 KV groups, paths", PATHS, flush=True)


if __name__ == "__main__":
    dev = torch.device("cuda")
    torch.manual_seed(3)
    for window in (0, 2048):
        for prefixes in ([0, 2047, 4100], [2048, 2049, 131072]):
            *_, worst = case(prefixes, window, dev)
            print("tree decode", window, prefixes, "worst", worst, flush=True)
    compact(dev)
    print("TREE KERNELS PASS", flush=True)
