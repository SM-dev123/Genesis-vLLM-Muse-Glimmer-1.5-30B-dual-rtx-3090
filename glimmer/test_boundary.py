"""Vocabulary-parallel embedding, INT4 W4A8 output head and exact top-k exchange on TP2."""
import os
import torch
import torch.distributed as dist
import torch.nn.functional as F
from native import ar_p2p
from boundary import Boundary,LOCAL
from weights import Target,rotate,norm
from smoke import error

def test(rank):
    nccl=dist.new_group(backend='nccl')
    target=Target('/bf16')
    embed=target.read('model.language_model.embed_tokens.weight','cpu')
    head=target.read('lm_head.weight','cpu')
    g=target.read('model.language_model.norm.weight','cpu').float()
    ids=torch.tensor([1,5,85,101023,101024,177770,200000,202047],device='cuda')
    start,end=rank*LOCAL,(rank+1)*LOCAL
    def prepare(t,gain=None):
        result=torch.empty((LOCAL,t.shape[1]),dtype=torch.half,device='cuda')
        for i in range(start,end,4096):
            a=t[i:min(i+4096,end)].cuda().float()
            if gain is not None:a=a*gain.cuda()
            result[i-start:i-start+len(a)]=rotate(a).half()
        return result
    full=torch.zeros((202048,6656),dtype=torch.half)
    full[start:end]=prepare(embed).cpu()
    heads=torch.zeros_like(full)
    heads[start:end]=prepare(head,g).cpu()
    boundary=Boundary(full,heads,rank,nccl)
    r=boundary.embedding(ids)
    hidden=norm(embed[ids.cpu()].cuda().float())
    e=error(r,rotate(hidden),.002)
    logits=boundary.local(r)
    # Reference: Glimmer final RMSNorm with its gain, BF16 head, multiplier and tanh cap.
    ref=20*torch.tanh(F.linear(norm(hidden)*g.cuda(),head[start:end].cuda().float())*(.19611613513818404/20))
    diff=error(logits,ref,.05)
    for z in (logits,logits.round(),torch.zeros_like(logits)):
        scores,candidates=boundary.candidates(z,64)
        buf=[torch.empty_like(z) for _ in range(2)]
        dist.all_gather(buf,z,group=nccl)
        whole=torch.cat(buf,-1)
        correct=torch.argsort(whole,dim=-1,stable=True,descending=True)[:,:64]
        assert torch.equal(candidates,correct)
        assert torch.equal(scores,whole.gather(1,correct))
    print(rank,'embedding',e,'head W4A8 vs BF16',diff,'top-64 exact',flush=True)
    dist.destroy_process_group(nccl)

if __name__=='__main__':
    rank=int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    dist.init_process_group('gloo')
    try:
        ar_p2p.inicializar(rank,2,dist.group.WORLD)
        test(rank)
    finally:
        dist.destroy_process_group()
