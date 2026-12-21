"""Numerical 1M address, tree-mask and sliding eviction tests on both ranks."""
import os
import torch
from attention import Pages, MAX_CONTEXT, tree

def test(rank):
    torch.cuda.set_device(rank)
    n=MAX_CONTEXT-16
    pages=[Pages.allocate(1,0 if i%4==3 else 2048,'cuda') for i in range(52)]
    size=sum(p.raw.numel()+4*p.table.numel() for p in pages)
    for p in pages:
        p.raw.zero_()
        p.validate_request(n,16)
    try:pages[0].validate_request(n+1,16)
    except ValueError:pass
    else:raise AssertionError('overrun')
    prefix=torch.tensor([n],device='cuda',dtype=torch.int32)
    parents=[-1]+[(i-1)//2 for i in range(1,16)]
    meta=tree(parents,'cuda')
    q=torch.ones((1,16,16,128),device='cuda',dtype=torch.half)
    def write(p,idx,values):
        k=torch.full((1,len(idx),128),8.,device='cuda')
        v=torch.tensor(values,device='cuda')[None,:,None].expand_as(k)
        p.put(torch.tensor(idx,device='cuda')[None],k,v)
    for p in pages:
        # Distinguish the very first page, both edges of the sliding mask
        # and a sibling of the accepted branch at the end of the sequence.
        if not p.window:write(p,[0],[18.])
        write(p,[n-2048,n-2047,n-2046,n+1,n+2,n+15],[12.,3.,5.,7.,9.,14.])
        got=p.decode(q,prefix,meta,p.window).float()
        for j in (0,1,2,15):
            values=[] if p.window else [18.,12.]
            d=(j+1).bit_length()-1
            if not p.window or d==0:values.append(3.)
            if not p.window or d<=1:values.append(5.)
            if j:values.append(9. if j==2 else 7.)
            if j==15:values.append(14.)
            expected=sum(values)/len(values)
            torch.testing.assert_close(got[0,j],torch.full_like(got[0,j],expected),rtol=.001,atol=.002)
    print(f'rank {rank}: 52 cache layers, {size} bytes, 1M global/local/tree sentinels passed')

if __name__=='__main__':test(int(os.environ['LOCAL_RANK']))
