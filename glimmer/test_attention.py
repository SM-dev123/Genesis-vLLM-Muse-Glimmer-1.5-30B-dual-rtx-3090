import torch
from attention import Pages,tree,q8
from smoke import error

def test(K,window):
    B,L=3,K+1
    end=4096+L
    prefix=torch.tensor([2047,2048,2049],device='cuda',dtype=torch.int32)
    parents=[-1]+[(i-1)//2 for i in range(1,L)]
    meta=tree(parents,'cuda')
    blocks=(end+127)//128
    p=Pages(torch.randperm(B*blocks,dtype=torch.int32,device='cuda').view(B,blocks))
    pos=torch.arange(end,device='cuda')[None].expand(B,-1)
    k,v=torch.randn(2,B,end,128,device='cuda',dtype=torch.half)
    p.put(pos,k,v)
    k,v=p.read(pos)
    q=torch.randn(B,L,16,128,device='cuda',dtype=torch.half)*3.87
    qi,qs=q8(q)
    qref=qi.float()*qs[...,None].float()
    def run():
        return p.decode(q,prefix,meta,window)
    y=run()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        g=run()
    worst=0
    for lengths in [[2047,2048,2049],[0,127,4096]]:
        prefix.copy_(torch.tensor(lengths,device='cuda'))
        graph.replay()
        for b,n in enumerate(lengths):
            for i in range(L):
                path=[i]
                while path[-1]:path.append(parents[path[-1]])
                start=max(0,n+len(path)-window) if window else 0
                ids=list(range(start,n))+[n+j for j in path[::-1]]
                idx=torch.tensor(ids,device='cuda')
                z=(qref[b,i]@k[b,idx].T/128**.5).softmax(-1)@v[b,idx]
                worst=max(worst,error(g[b,i],z,.002))
    src=prefix[:,None]+torch.tensor([2,5,6],device='cuda')
    dst=prefix[:,None]+torch.arange(1,4,device='cuda')
    old=p.read(src)
    p.compact(src,dst)
    for x,y in zip(old,p.read(dst)):assert torch.equal(x,y)
    print('SK30',K,window,worst,flush=True)

if __name__=='__main__':
    torch.manual_seed(11)
    for K in (8,15,7,3):
        for w in (0,2048):
            test(K,w)

def fused_writer_test():
    from weights import norm,rope,h
    B,L=2,9
    meta=tree([-1,0,0,1,1,2,2,3,3],'cuda')
    freq=500000.**(-torch.arange(64,device='cuda').float()/64)
    prefix=torch.tensor([2047,65534],dtype=torch.int32,device='cuda')
    blocks=514
    table=torch.randperm(B*blocks,dtype=torch.int32,device='cuda').view(B,blocks)
    p=Pages(table)
    ref=Pages(table)
    pos=prefix[:,None]+torch.arange(L,device='cuda')
    x=torch.randn(B,L,4352,device='cuda',dtype=torch.half)
    for w in (0,2048):
        p.raw.zero_()
        ref.raw.zero_()
        y=p.project(x,prefix,meta,w,freq)
        q,k,v,_=x.float().split([2048,128,128,2048],-1)
        q,k=norm(q.reshape(B,L,16,128))*3.87,norm(k.unsqueeze(-2))
        if w:
            angles=prefix[:,None]+meta[0]
            q,k=rope(q,angles),rope(k,angles)
        ref.put(pos,h(k.squeeze(-2),128),v)
        z=ref.decode(h(q,128),prefix,meta,w)
        print('fused pack',w,error(y,z,.005),flush=True)
        for a,b in zip(p.read(pos),ref.read(pos)):error(a,b,.005)

if __name__=='__main__':
    fused_writer_test()
