"""Glimmer target decoder, TP2, Genesis execution primitives."""
import torch
import torch.distributed as dist
from native import Linear, Fusions, reduce
from weights import GROUPS, rotate, norm, signs, tp_shard
from attention import q8

def prefill_reduce(x,group):
    from vllm._genesis import ar_int8
    if len(x)<ar_int8.m_min():
        if x.numel()*2<=1048576:return reduce(x,True)
        dist.all_reduce(x,group=group)
        return x
    quant,combine=ar_int8._compilados()
    q,s=quant(x,64)
    def exchange(a):
        gathered=torch.empty((len(x)*2,a.size(-1)),device=x.device,dtype=a.dtype)
        dist.all_gather_single(gathered,a,group=group)
        return gathered
    return combine(exchange(q),exchange(s),len(x),64,2,x.dtype)

class Block:
    def __init__(self, data, i, rank):
        tensors={name:(data[name+'.p'],data[name+'.s']) for names in GROUPS.values() for name in names}
        self.proj={name:Linear(*tp_shard(tensors,name,rank,'cuda')) for name in GROUPS}
        self.window=0 if i%4==3 else 2048
        self.gamma=[data[k].cuda() for k in ('post_attention_layernorm','post_feedforward_layernorm')]
        self.signs=signs(torch.device('cuda',rank)).half()
        self.freq=500000.**(-torch.arange(64,device='cuda').float()/64)
        self.f=Fusions()

    def __call__(self,r,q,s,pages,prefix,meta,next_factor,compressed):
        p=self.proj
        z=p['qkvg'](q,s)
        a=pages.project(z.view(len(prefix),-1,4352),prefix,meta,self.window,self.freq)
        q,s=self.f.gate(a.view(-1,2048),z[:,2304:],p['o'].factor)
        y=reduce(p['o'](q,s),compressed)
        r,q,s=self.f.residual(y,r,self.gamma[0],self.signs,p['up'].factor)
        q,s=self.f.silu(p['up'](q,s),p['down'].factor)
        y=reduce(p['down'](q,s),compressed)
        return self.f.residual(y,r,self.gamma[1],self.signs,next_factor)

    def prefill(self,state,pages,prefix,next_factor,nccl):
        from prefill import prefill
        p=self.proj
        r,q,s=state
        z=p['qkvg'](q,s)
        a=prefill(pages,prefix,z,self.freq)
        q,s=self.f.gate(a.view(-1,2048),z[:,2304:],p['o'].factor)
        y=prefill_reduce(p['o'](q,s),nccl)
        r,q,s=self.f.residual(y,r,self.gamma[0],self.signs,p['up'].factor)
        q,s=self.f.silu(p['up'](q,s),p['down'].factor)
        y=prefill_reduce(p['down'](q,s),nccl)
        return self.f.residual(y,r,self.gamma[1],self.signs,next_factor)

def initial(x,b):
    r=rotate(x).half()
    q,s=q8(norm(r.float()))
    return r,q,s.float()[:,None]*b.proj['qkvg'].factor

