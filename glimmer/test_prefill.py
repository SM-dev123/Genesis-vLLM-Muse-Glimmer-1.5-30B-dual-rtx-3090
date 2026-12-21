import torch
from attention import Pages,tree
from prefill import prefill
from smoke import error
from weights import norm,rope
import torch.nn.functional as F

torch.manual_seed(102)
freq=500000.**(-torch.arange(64,device='cuda').float()/64)
x=torch.randn(2450,4352,device='cuda',dtype=torch.half)
for window in (0,2048):
    pool=Pages.allocate(1,window,'cuda',capacity=len(x))
    q,k,v,_=x.float().split([2048,128,128,2048],-1)
    q,k=norm(q.view(-1,16,128))*3.87,norm(k[:,None,:])
    pos=torch.arange(len(x),device='cuda')
    if window:q,k=rope(q,pos),rope(k,pos)
    ix=torch.cat((pos[:2],pos[2046:2051],pos[2342:2347],pos[-10:]))
    d=ix[:,None]-pos[None,:]
    mask=(d>=0)&((d<window) if window else True)
    ref=F.scaled_dot_product_attention(q[ix].transpose(0,1),k.transpose(0,1),
        v[None],attn_mask=mask).transpose(0,1)
    a=prefill(pool,0,x[:2345].contiguous(),freq,512)
    b=prefill(pool,2345,x[2345:-8].contiguous(),freq,512)
    c=pool.project(x[-8:][None],torch.tensor([len(x)-8],device='cuda',dtype=torch.int32),
                   tree(list(range(-1,7)),'cuda'),window,freq)[0]
    out=torch.cat((a,b,c))[ix]
    print('prefill+decode',window,error(out,ref,.055),flush=True)
