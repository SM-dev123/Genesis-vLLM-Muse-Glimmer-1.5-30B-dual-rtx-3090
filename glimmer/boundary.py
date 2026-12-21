"""Vocabulary-parallel Glimmer input and output in the Genesis residual basis."""
from native import vllm
import torch
import torch.distributed as dist
import torch.nn.functional as F
from native import Linear
if vllm is None:
    def cuantizar_int4_grupo(w):
        n,k=w.shape
        assert k%128==0
        wf=w.float().reshape(n,k//128,128)
        scale=wf.abs().amax(2).clamp_min(1e-8)/7.
        q=(wf/scale[...,None]).round().clamp(-8,7).to(torch.int32)+8
        q=q.reshape(n,k).to(torch.int32)
        qt=q.t().contiguous()
        packed=torch.zeros(k//8,n,dtype=torch.int32,device=w.device)
        for i in range(8): packed|=qt[i::8]<<(4*i)
        return packed,scale.t().contiguous().to(w.dtype)
else:
    from vllm._genesis.lm_head_int4 import cuantizar_int4_grupo
from native import reduce
from attention import q8
from weights import norm

VOCAB=202048
LOCAL=VOCAB//2

def rank_shard(t,rank):
    assert t.shape==(VOCAB,6656)
    return t[rank*LOCAL:(rank+1)*LOCAL]

class Boundary:
    def __init__(self,embed,head,rank,nccl):
        self.offset=rank*LOCAL
        self.group=nccl
        self.embed=rank_shard(embed,rank).to('cuda',torch.float16)
        # Pad only after sharding. Keep real token indices contiguous between GPUs.
        parts=[]
        for w in rank_shard(head,rank).split(4096):
            parts.append(cuantizar_int4_grupo(w.to('cuda',torch.float16)))
        packed,scales=[torch.cat(chunks,dim=1).T.contiguous() for chunks in zip(*parts)]
        pad=(-LOCAL)%128
        self.output=Linear(F.pad(packed,(0,0,0,pad)),F.pad(scales,(0,0,0,pad)))

    def embedding(self,ids):
        j=ids-self.offset
        x=F.embedding(j.clamp(0,LOCAL-1),self.embed)
        x.masked_fill_(((j<0)|(j>=LOCAL))[...,None],0)
        if x.numel()*2<=1048576:
            x=reduce(x,False)
        else:
            dist.all_reduce(x,group=self.group)
        return norm(x.float()).half()

    def local(self,r):
        q,s=q8(norm(r.float()))
        raw=self.output(q,s.float()[:,None]*self.output.factor)[:,:LOCAL]
        return 20*torch.tanh(raw.float()*(0.19611613513818404/20))

    def candidates(self,logits,k):
        """Exchange only local winners for top-k sampling. Break ties by token id."""
        if not 1<=k<=64:raise ValueError('candidate count')
        # Monotone FP32 key with the inverted global ID as the low bits.
        # Only 2*k 64-bit candidates per row cross the PCIe link.
        bits=(logits+0.).contiguous().view(torch.int32)
        order=(bits ^ ((bits >> 31) & 0x7fffffff)).long()
        ids=torch.arange(self.offset,self.offset+LOCAL,device=logits.device)
        keys=((order<<18) | (262143-ids))
        local=torch.topk(keys,k,dim=-1,sorted=False).values
        dst=torch.empty((len(local)*2,k),dtype=local.dtype,device=local.device)
        dist.all_gather_single(dst,local,group=self.group)
        winners=torch.topk(dst.view(2,len(local),k).transpose(0,1).reshape(len(local),2*k),k).values
        enc=(winners>>18).int()
        scores=(enc ^ ((enc >> 31) & 0x7fffffff)).view(torch.float32)
        return scores,262143-(winners&262143)
