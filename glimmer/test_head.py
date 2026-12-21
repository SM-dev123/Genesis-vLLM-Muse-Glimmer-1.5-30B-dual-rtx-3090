"""Chunked PN139 quantizer (genesis_glimmer/head.py) against Genesis's cuantizar_int4_grupo."""
import torch
from vllm._genesis import lm_head_int4 as L
from vllm._genesis.glimmer.head import quantize_rows

torch.manual_seed(1)
w = (torch.randn(20037, 6656, device="cuda") * 0.02).half()
w[5, :128] *= 40
a = L.cuantizar_int4_grupo(w)
b = quantize_rows(w)
assert all(torch.equal(x, y) for x, y in zip(a, b)), "mismatch"
print("quantize_rows identical", tuple(a[0].shape), tuple(a[1].shape), flush=True)
