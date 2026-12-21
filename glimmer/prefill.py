"""Single-request PN131-style prefill. Reuse integer pages and merge bounded FP16 tiles."""
from functools import lru_cache
import torch
from native import Kernel,ROOT
from attention import Pages

@lru_cache(None)
def kernels(device,window):
    src=str(ROOT/'cuda/fusions.cu')
    return (Kernel(src,'gl_pack',[f'-DLOCAL_ROPE={int(bool(window))}','-DPREFILL=1'],warps=18),
            Kernel(src,'gl_read',warps=4),Kernel(src,'gl_commit',warps=4))

def prefill(cache,prefix,x,freq,tile=65536):
    from flashinfer import single_prefill_with_kv_cache,merge_state_in_place
    n=x.shape[0]
    cache.validate_request(prefix,n)
    assert cache.table.shape[0]==1 and cache.window in (0,2048)
    assert n<=8192 and tile>=64 and x.shape==(n,4352) and x.dtype==torch.half and x.is_contiguous()
    pack,read,commit=kernels(x.device,cache.window)
    stage=Pages.allocate(1,0,x.device,cache.block,n)
    q=torch.empty((n,16,128),dtype=torch.half,device=x.device)
    length=torch.tensor([prefix],device=x.device,dtype=torch.int32)
    pos=torch.arange(n,device=x.device,dtype=torch.int32)
    pack.lanzar((n,1),[x,stage.table,stage.table.stride(0),length,pos,freq,n,
                  stage.block,stage.raw,q,q])
    left=cache.window-1
    history=min(prefix,left) if left>=0 else min(prefix,tile)
    k,v=torch.empty((2,history+n,1,128),dtype=torch.half,device=x.device)
    def materialize(p,start,size,offset):
        if size:
            read.lanzar((size,1),[p.raw,p.table,p.block,start,k[offset:],v[offset:]])
    materialize(cache,prefix-history,history,0)
    materialize(stage,0,n,history)
    out,lse=single_prefill_with_kv_cache(q,k,v,causal=True,window_left=left,
                                         backend='fa2',return_lse=True)
    if not cache.window:
        for i in range(0,prefix-history,tile):
            size=min(tile,prefix-history-i)
            materialize(cache,i,size,0)
            part,mass=single_prefill_with_kv_cache(q,k[:size],v[:size],causal=False,
                                                    backend='fa2',return_lse=True)
            merge_state_in_place(out,lse,part,mass)
    start=max(0,n-cache.window) if cache.window else 0
    commit.lanzar((n-start,1),[stage.raw,cache.raw,cache.table,cache.block,start,prefix])
    return out
