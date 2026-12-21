"""TP2 two-layer functional benchmark. No production service or model selection."""
import argparse
import os
import torch
import torch.distributed as dist
from safetensors.torch import load_file
from weights import unrotate
from native import ar_p2p
from attention import Pages, tree
from smoke import error

from decoder import Block, initial

def check(block,data,rank,i):
    # Compare against a separately evaluated, full-width PyTorch W4 layer.
    # Run 16 serial-prefix chunks to exercise page writes and absolute RoPE.
    x=data['x'][0].cuda()
    ref=data['w4'][0].cuda()
    p=Pages(torch.tensor([[0]],dtype=torch.int32,device='cuda'))
    meta=tree(list(range(-1,7)),'cuda')
    pieces=[]
    for start in range(0,len(x),8):
        prefix=torch.tensor([start],device='cuda',dtype=torch.int32)
        r,q,s=initial(x[start:start+8],block)
        pieces.append(block(r,q,s,p,prefix,meta,block.proj['qkvg'].factor,False)[0])
    y=unrotate(torch.cat(pieces).float())
    v=error(y,ref,.15)
    if rank==0:print('W4A8 vs W4',i,v,flush=True)

def bench(blocks,k,rank,compressed,context):
    length=k+1
    meta=tree([-1]+[(i-1)//2 for i in range(1,length)],'cuda')
    prefix=torch.tensor([context],device='cuda',dtype=torch.int32)
    pp=[Pages.allocate(1,b.window,'cuda',capacity=context+length) for b in blocks]
    for p in pp:
        p.validate_request(context,length)
        start=max(0,context-2048) if p.window else 0
        for offset in range(start,context,16384):
            pos=torch.arange(offset,min(context,offset+16384),device='cuda')[None]
            p.put(pos,*torch.randn((2,1,pos.numel(),128),device='cuda'))
    x=torch.randn(length,6656,device='cuda')
    first=initial(x,blocks[0])
    def run():
        state=first
        for i,b in enumerate(blocks):
            state=b(*state,pp[i],prefix,meta,blocks[(i+1)%len(blocks)].proj['qkvg'].factor,compressed)
        return state[0]
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3): ref=run()
    torch.cuda.synchronize()
    dist.barrier()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=stream):
        out=run()
    graph.replay()
    e=error(out,ref,1.e-4)
    for _ in range(8): graph.replay()
    torch.cuda.synchronize()
    dist.barrier()
    a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(100):graph.replay()
    b.record()
    b.synchronize()
    elapsed=a.elapsed_time(b)/100
    if rank==0:print('TP2 graph two layers',k,context,compressed,'ms',elapsed,'replay error',e,flush=True)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--local-layer',type=int,default=10)
    parser.add_argument('--context',type=int,default=2049)
    from pathlib import Path
    parser.add_argument('--converted',type=Path)
    args=parser.parse_args()
    rank=int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    torch.manual_seed(24)
    dist.init_process_group('gloo')
    try:
        ar_p2p.inicializar(rank,2,dist.group.WORLD)
        blocks=[]
        for i in (args.local_layer,3):
            if args.converted:
                from package_weights import load_layer
                data=load_layer(args.converted,i)
                data.update(load_file(args.converted/f'test-{i}.safetensors'))
            else:
                data=load_file(f'/work/preview-{i}.safetensors')
            block=Block(data,i,rank)
            check(block,data,rank,i)
            blocks.append(block)
        for k in (8,15,7,3):
            for compressed in (False,True):
                bench(blocks,k,rank,compressed,args.context)
    finally:
        dist.destroy_process_group()

if __name__=='__main__':main()
