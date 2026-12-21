"""Distributed numerical comparisons against independent PyTorch calculations."""
import os
import torch
import torch.distributed as dist
import torch.nn.functional as F

def error(got, expected, limit):
    v = float((got.float()-expected.float()).norm()/expected.float().norm().clamp_min(1e-8))
    assert v < limit, (v,limit,got.shape)
    return round(v,7)

def had(x,b):
    m=torch.ones(1,1,device=x.device)
    while m.shape[0]<b:
        m=torch.cat((torch.cat((m,m),1),torch.cat((m,-m),1)))
    return (x.float().reshape(-1,b)@m/b**.5).view(x.shape)

def check(rank, gemm):
    from native import Fusions, ar_p2p, reduce, Linear
    torch.manual_seed(2026+rank)
    def rand(*shape):
        return torch.randn(*shape,dtype=torch.half,device='cuda')
    a=Fusions()
    fac=torch.ones((),device='cuda')
    ar_p2p.inicializar(rank,2,dist.group.WORLD)
    for m in (1,9,16,36):
        y,r=rand(m,6656),rand(m,6656)
        g=rand(6656).float()
        sign=rand(6656).sign()
        z,q,s=a.residual(y,r,g,sign,fac)
        ref=(r.float()+had(F.rms_norm(y.float(),(6656,),g,1e-8)*sign,512)).half()
        res=error(z,ref,.001)
        pre=error(q*s,F.rms_norm(ref.float(),(6656,),eps=1e-5),.016)
        x=rand(m,19968)
        gate,up=x.float().chunk(2,dim=-1)
        q,s=a.silu(x,fac)
        mlp=error(q*s,had((F.silu(gate)*up).half(),256),.03)
        x,g=rand(m,2048),rand(m,2048)
        q,s=a.gate(x,g,fac)
        att=error(q*s,had(x*g.sigmoid(),128),.022)
        cpu=y.cpu()
        dist.all_reduce(cpu)
        p0=error(reduce(y,False),cpu.cuda(),1e-6)
        p1=error(reduce(y,True),cpu.cuda(),.014)
        print('fusion and P2P',rank,m,res,pre,mlp,att,p0,p1,flush=True)
    if gemm:
        for k,n in [(6656,4352),(2048,6656),(6656,19968),(9984,6656)]:
            p=torch.randint(-2**31,2**31,(n,k//8),device='cuda',dtype=torch.int32)
            scales=torch.empty(n,k//128,device='cuda',dtype=torch.half).uniform_(.0004,.002)
            layer=Linear(p,scales)
            u=(((p.unsqueeze(-1)>>torch.arange(0,32,4,device='cuda',dtype=torch.int32))&15)-8)
            w=(u.half().view(n,-1,128)*scales[...,None]).view(n,k)
            del u
            for m in (1,9,16,128):
                q=torch.randint(-100,101,(m,k),dtype=torch.int8,device='cuda')
                z=layer(q,torch.ones((m,1),device='cuda')*layer.factor*.01)
                e=error(z,F.linear(q.half()*.01,w),.006)
                if rank==0:print('PN130',m,k,n,e,flush=True)

if __name__=='__main__':
    import sys
    rank=int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    dist.init_process_group('gloo')
    try:
        check(rank,'--gemm' in sys.argv)
    finally:
        dist.destroy_process_group()
