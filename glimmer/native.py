"""Small TP2 executor. Calls PN130, PN152 and SK-25 directly without a fallback."""
from pathlib import Path
import torch
try:
    import vllm
except ModuleNotFoundError:
    vllm=None

import os
ROOT = Path(__file__).resolve().parent
GENESIS = Path(os.environ.get('GENESIS_ROOT', ROOT.parent))
if vllm is not None:
    vllm.__path__.insert(0, str(GENESIS / 'vllm'))
if vllm is None or not hasattr(vllm,"_custom_ops"):
    Kernel=had_salidas=ar_p2p=ops=scalar_types=marlin_make_workspace_new=marlin_permute_scales=None
else:
    from vllm._genesis.kernels.ptx_lab import Kernel
    from vllm._genesis import had_salidas, ar_p2p
    from vllm import _custom_ops as ops
    from vllm.scalar_type import scalar_types
    from vllm.model_executor.layers.quantization.utils.marlin_utils import marlin_make_workspace_new, marlin_permute_scales

class Linear:
    def __init__(self, packed, scales):
        from vllm._genesis import marlin_s16
        if not marlin_s16.cargar():
            raise RuntimeError("PN130 was not built")
        self.gemm = marlin_s16.marlin_gemm
        self.n, self.k = packed.shape[0], packed.shape[1]*8
        self.empty = torch.empty(0, device=packed.device, dtype=torch.int32)
        assert packed.dtype == torch.int32 and scales.shape == (self.n, self.k//128)
        assert self.k%128==0 and self.n%64==0 and scales.dtype==torch.half
        self.w = ops.gptq_marlin_repack(packed.T.contiguous(), self.empty,
                                        self.k, self.n, 4, is_a_8bit=True)
        s = marlin_permute_scales(scales.T.contiguous(), self.k, self.n, 128, is_a_8bit=True)
        self.s, self.factor = marlin_s16.procesar_escalas(s)
        self.workspace = marlin_make_workspace_new(packed.device)

    def __call__(self, q, scale):
        assert q.dtype==torch.int8 and q.shape[1]==self.k and q.is_contiguous()
        return self.gemm(q, None, self.w, None, self.s, scale, None, self.empty,
                         self.empty, self.empty, self.workspace, scalar_types.uint4b8,
                         q.shape[0], self.n, self.k, use_fp32_reduce=True)

def allocate(rows, width, device):
    return (torch.empty((rows,width),device=device,dtype=torch.int8),
            torch.empty((rows,1),device=device,dtype=torch.float32))

class Fusions:
    def __init__(self):
        src = str(ROOT / 'cuda/fusions.cu')
        self.down = Kernel(src,'gl_silu',warps=20)
        self.post = Kernel(src,'gl_post',warps=13)

    def silu(self, x, factor):
        assert x.shape[1:]==(19968,) and x.is_contiguous() and x.dtype==torch.half
        q,s = allocate(len(x),9984,x.device)
        self.down.lanzar((len(x),1), [x,q,s,factor])
        return q,s

    def residual(self, y, r, gamma, signs, factor):
        assert y.shape==r.shape and y.shape[1:]==(6656,) and y.dtype==r.dtype==torch.half
        assert gamma.numel()==signs.numel()==6656 and signs.dtype==torch.half and gamma.dtype==torch.float
        assert all(t.is_contiguous() for t in (y,r,gamma,signs))
        out = torch.empty_like(r)
        q,s = allocate(len(r),6656,r.device)
        self.post.lanzar((len(r),1),[y,r,gamma,signs,out,q,s,factor])
        return out,q,s

    @staticmethod
    def gate(x,g,factor):
        return had_salidas.cabeza_q8_cuda(x,g,factor,factor,1,128,0.)

def reduce(x, compressed):
    if compressed and ar_p2p.sirve_i8(x):
        return ar_p2p.all_reduce_i8(x)
    if not compressed and ar_p2p.sirve(x):
        return ar_p2p.all_reduce(x)
    raise RuntimeError("PN152 ineligible")
