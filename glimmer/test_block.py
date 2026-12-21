"""Test distributed prompt processing, branching and the first token after compaction."""
import os
import torch
import torch.distributed as dist
from safetensors.torch import load_file
from native import ar_p2p
from attention import Pages,tree
from decoder import Block,initial
from smoke import error

def test(b,group,rank,context,compressed,pad):
    pages=Pages.allocate(1,b.window,'cuda',capacity=context+16)
    factor=b.proj['qkvg'].factor
    x=torch.randn(context+16,6656,device='cuda')
    start=initial(x[:context],b)
    y=b.prefill(start,pages,0,factor,group)[0]
    assert torch.isfinite(y).all()
    def step(p,pos,indices,parents):
        if pad and len(indices)==1:
            indices=indices*9
            parents=[-1]+[0]*8
        state=initial(x[indices],b)
        prefix=torch.tensor([pos],device='cuda',dtype=torch.int32)
        return b(*state,p,prefix,tree(parents,'cuda'),factor,compressed)[0]
    serial=Pages.allocate(1,b.window,'cuda',capacity=context+16)
    serial.raw.copy_(pages.raw)
    branch=step(pages,context,list(range(context,context+9)),[-1,0,0,1,1,2,2,5,5])
    path=[0,2,5,8]
    src=torch.tensor([path],device='cuda')+context
    dst=context+torch.arange(len(path),device='cuda')[None]
    pages.compact(src,dst)
    errs=[]
    for j,u in enumerate(path):
        actual=step(serial,context+j,[context+u],[-1])
        errs.append(error(actual[:1],branch[u:u+1],1.))
    a=step(serial,context+len(path),[context+9],[-1])
    c=step(pages,context+len(path),[context+9],[-1])
    errs.append(error(c[:1],a[:1],1.))
    for k,j in zip(pages.read(dst),serial.read(dst)):errs.append(error(k,j,1.))
    if rank==0:print('branch+commit',b.window,context,compressed,pad,errs,flush=True)

if __name__=='__main__':
    rank=int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    torch.manual_seed(7)
    dist.init_process_group('gloo')
    try:
        ar_p2p.inicializar(rank,2,dist.group.WORLD)
        group=dist.new_group(backend='nccl')
        for layer in (3,10):
            data=load_file(f'/work/preview-{layer}.safetensors')
            block=Block(data,layer,rank)
            for compressed in (True,False):
                for pad in (False,True):
                    torch.manual_seed(7)
                    test(block,group,rank,2302,compressed,pad)
        dist.destroy_process_group(group)
    finally:
        dist.destroy_process_group()
