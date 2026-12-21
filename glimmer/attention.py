"""Glimmer integer tree attention over a paged, per-rank KV pool."""
import ctypes
import functools
import math
import torch
from native import Kernel, ROOT

@functools.lru_cache(None)
def kernels(device,window,tiles):
    src=str(ROOT/'cuda/sk30_glimmer.cu')
    defs=[f'-DWINDOW={window}',f'-DTILES={tiles}']
    return Kernel(src,'sk30_decode',defs,8),Kernel(src,'gl_merge',defs,4)

def tree(parents, device):
    # Slots use DFS order. Logical RoPE and window bounds use depth.
    depth,bits=[],[]
    for i,p in enumerate(parents):
        if not (-1 <= p < i and (p==-1)==(i==0) and i<16):
            raise ValueError('invalid tree')
        depth.append(0 if i==0 else depth[p]+1)
        bits.append((0 if i==0 else bits[p]) | (1<<i))
    return torch.tensor([depth,bits],dtype=torch.int32,device=device)

def q8(x):
    s=(x.float().abs().amax(-1)/127).clamp_min(2**-24).half()
    return (x.float()/s.float()[...,None]).round().clamp(-127,127).to(torch.int8),s

MAX_CONTEXT=1<<20

class Pages:
    @classmethod
    def allocate(cls,batch,window,device,block=128,capacity=MAX_CONTEXT):
        """One TP rank. Bound local storage even when the RoPE position reaches 1M.
        Reserve an extra page for alignment and all 16 uncommitted tree positions.
        """
        if not (0<capacity<=MAX_CONTEXT and batch>0 and window in (0,2048)
                and block>=64 and block%64==0):
            raise ValueError("invalid KV cache geometry")
        columns=math.ceil(capacity/block)
        physical=min(columns,math.ceil((window-1+16)/block)+1) if window else columns
        rows=torch.arange(batch,dtype=torch.int32,device=device)
        cols=torch.arange(columns,dtype=torch.int32,device=device)
        table=rows[:,None]*physical+cols[None,:]%physical
        pool=cls(table,block,batch*physical)
        pool.window=window
        pool.capacity=capacity
        return pool

    def validate_request(self,prefix,length):
        if prefix<0 or length<1 or prefix+length>self.capacity:
            raise ValueError("KV request exceeds capacity")

    def __init__(self,table,block=128,physical=None):
        assert table.dtype==torch.int32 and table.is_contiguous() and block%64==0
        self.table,self.block=table,block
        self.capacity=table.shape[1]*block
        self.window=None
        self.raw=torch.empty(physical or table.numel(),block*260,device=table.device,dtype=torch.int8)
        self.k=self.raw[:,:block*128].view(-1,block,128)
        self.v=self.raw[:,block*128:block*256].view(-1,128,block).transpose(1,2)
        self.s=self.raw[:,block*256:].view(torch.half).view(-1,block,2)

    def slots(self,pos):
        return self.table.gather(1,(pos//self.block).long()).long(),(pos%self.block).long()

    def put(self,pos,k,v):
        addr=self.slots(pos)
        ki,ks=q8(k)
        vi,vs=q8(v)
        self.k[addr]=ki
        self.v[addr]=vi
        self.s[addr]=torch.stack((ks,vs),-1)

    def compact(self,src,dst):
        # Stage each plane before moving overlapping positions.
        a,b=self.slots(src),self.slots(dst)
        for t in (self.k,self.v,self.s):
            t[b]=t[a]

    def read(self,pos):
        a=self.slots(pos)
        s=self.s[a].float()
        return self.k[a]*s[...,:1],self.v[a]*s[...,1:]

    def project(self,qkvg,prefix,metadata,window,freq,groups=32):
        B,L,N=qkvg.shape
        assert self.window in (window,None) and B==len(self.table) and 1<=L<=16
        assert N==4352 and qkvg.dtype==torch.half and qkvg.is_contiguous()
        assert prefix.dtype==metadata.dtype==torch.int32 and metadata.shape==(2,L)
        assert freq.dtype==torch.float and freq.numel()==64
        pack=pack_kernel(qkvg.device,window)
        shape=(B,((L+3)//4)*64)
        qi=torch.zeros((*shape,128),device=qkvg.device,dtype=torch.int8)
        qs=torch.zeros(shape,device=qkvg.device,dtype=torch.float)
        pack.lanzar((L,B),[qkvg,self.table,self.table.stride(0),prefix,metadata[0],freq,
                     L,self.block,self.raw,qi,qs])
        return self.decode(qkvg.view(B,L,34,128)[:,:,:16],prefix,metadata,window,groups,(qi,qs))

    def decode(self,q,prefix,metadata,window,groups=32,packed=None):
        B,L,H,D=q.shape
        assert self.window in (window,None)
        assert (H,D)==(16,128) and 1<=L<=16 and 1<=groups<=128
        assert window in (0,2048) and prefix.dtype==torch.int32 and prefix.shape==(B,)
        assert metadata.shape==(2,L) and B==self.table.shape[0]
        assert metadata.dtype==torch.int32 and metadata.is_contiguous() and prefix.is_contiguous()
        tiles=(L+3)//4
        rows=tiles*64
        dec,merge=kernels(q.device,window,tiles)
        seqlen=torch.empty_like(prefix)
        lim,base,mask,first=torch.empty((4,B,rows),dtype=torch.int32,device=q.device).unbind()
        layout_kernel(q.device).lanzar((B,1),[prefix,metadata,L,seqlen,lim,base,mask,first])
        if packed is None:
            qi,qs=q8(torch.nn.functional.pad(q,(0,0,0,0,0,tiles*4-L)))
            qs=qs.float()*(math.log2(math.e)/math.sqrt(D))
        else:
            qi,qs=packed
        out=torch.empty_like(q,dtype=torch.half,memory_format=torch.contiguous_format)
        op=torch.empty((groups,B,rows,D),device=q.device,dtype=torch.half)
        mp=torch.empty((groups,B,rows),device=q.device,dtype=torch.float)
        lp=torch.empty_like(mp)
        dec.lanzar((groups,B*tiles),[qi,qs,self.raw,self.table,self.table.stride(0),seqlen,
                   lim,base,mask,1,self.block,ctypes.c_int64(self.raw.stride(0)),first,groups,
                   op,mp,lp],shared=2*64*144+2*128*80+64*72*2+2*64*4+4*64*4)
        merge.lanzar((L*H,B),[op,mp,lp,groups,rows,out])
        return out

@functools.lru_cache(None)
def pack_kernel(device,window):
    return Kernel(str(ROOT/'cuda/fusions.cu'),'gl_pack',[f'-DLOCAL_ROPE={int(bool(window))}'],warps=18)

@functools.lru_cache(None)
def layout_kernel(device):
    return Kernel(str(ROOT/'cuda/fusions.cu'),'gl_layout',warps=8)
