"""Glimmer target rotation and GPTQ. Reuses the pinned IdiotSavant solver and packer."""
import sys
import json
import math
import hashlib
from pathlib import Path
from functools import lru_cache

import torch
import torch.nn.functional as F
from safetensors import safe_open
import os
ROOT=Path(__file__).resolve().parent
GENESIS=Path(os.environ.get('GENESIS_ROOT',ROOT.parent))
sys.path.insert(0,str(GENESIS/'entrenamiento/idiotsavant'))
import idiotsavant as genesis

WIDTH=6656
MLP=19968
SPECS={
    'self_attn.q_proj':(4096,WIDTH), 'self_attn.k_proj':(256,WIDTH),
    'self_attn.v_proj':(256,WIDTH), 'self_attn.gate_proj':(4096,WIDTH),
    'self_attn.o_proj':(WIDTH,4096), 'mlp.gate_proj':(MLP,WIDTH),
    'mlp.up_proj':(MLP,WIDTH), 'mlp.down_proj':(WIDTH,MLP),
    **{key:(WIDTH,) for key in ('input_layernorm','pre_feedforward_layernorm',
                                'post_attention_layernorm','post_feedforward_layernorm')}
}
GROUPS={'qkvg':tuple(SPECS)[:4], 'o':('self_attn.o_proj',),
        'up':('mlp.gate_proj','mlp.up_proj'), 'down':('mlp.down_proj',)}

class Target:
    def __init__(self, path, preview=False, wait=False):
        self.path=Path(path)
        self.preview=preview
        self.wait=wait
        self.config=json.loads((self.path/'config.json').read_text())['text_config']
        self.manifest=json.loads((ROOT/'target.json').read_text())
        for key,value in dict(hidden_size=WIDTH,intermediate_size=MLP,head_dim=128,
                num_hidden_layers=52,num_attention_heads=32,num_key_value_heads=2,
                qk_scale_factor=3.87,rms_norm_eps=1e-5,post_norm_eps=1e-8,sliding_window=2048,
                layer_types=['sliding_attention']*3+['full_attention']).items():
            if self.config[key]!=(value*13 if key=='layer_types' else value):
                raise ValueError(key)
        self.map={}
        self.partial=set()
        self.loaded=set()
        self.scan()
        if not preview and not wait and len(self.loaded)!=len(self.manifest['shards']):
            raise FileNotFoundError('target download incomplete')

    def scan(self):
        """Add every newly completed shard after verifying its size and SHA256."""
        for name,meta in self.manifest['shards'].items():
            if name in self.loaded: continue
            p=self.path/name
            if not p.exists():
                if not self.preview: continue
                candidates=list((self.path/'.cache/huggingface/download').glob('*.'+meta['sha256']+'.*.incomplete'))
                if not candidates: continue
                p=max(candidates,key=lambda x:x.stat().st_size)
                self.partial.add(p)
            with p.open('rb') as f:
                if p not in self.partial:
                    if p.stat().st_size!=meta['size'] or hashlib.file_digest(f,'sha256').hexdigest()!=meta['sha256']:
                        raise ValueError('checksum '+name)
                    f.seek(0)
                n=int.from_bytes(f.read(8),'little')
                if not 0<n<8_000_000: raise ValueError('header')
                header=json.loads(f.read(n))
                for k,v in header.items():
                    if k=='__metadata__': continue
                    a,b=v['data_offsets']
                    if not (0<=a<b<=meta['size']-8-n): raise ValueError(k)
                    if b+n+8<=p.stat().st_size:
                        if k in self.map: raise ValueError('duplicate key '+k)
                        self.map[k]=(p,v['shape'],v['dtype'],a+n+8,b-a)
            self.loaded.add(name)

    def require(self,keys,poll=20):
        """Block until every key is in a verified shard (wait mode only)."""
        import time
        announced=False
        while True:
            missing=[k for k in keys if k not in self.map]
            if not missing: return
            if not self.wait: raise KeyError(missing[0])
            if not announced:
                print('waiting for verified shard with',missing[0],flush=True)
                announced=True
            time.sleep(poll)
            self.scan()

    def layer_keys(self,i):
        return [f'model.language_model.layers.{i}.{name}.weight' for name in SPECS]

    def read(self,k,device):
        p,shape,dtype,offset,count=self.map[k]
        if dtype!='BF16' or count!=math.prod(shape)*2: raise ValueError(k)
        if p not in self.partial:
            with safe_open(str(p),framework='pt',device='cpu') as f:
                return f.get_tensor(k).to(device)
        # Read only fully arrived ranges into private RAM. Never map a file
        # while it is being written. Never publish from preview mode.
        with p.open('rb') as f:
            f.seek(offset)
            blob=bytearray(count)
            if f.readinto(blob)!=count: raise EOFError(k)
        return torch.frombuffer(blob,dtype=torch.bfloat16).reshape(shape).to(device)

    def layer(self,i,device,matrices=torch.float32):
        out={}
        for name,shape in SPECS.items():
            k=f'model.language_model.layers.{i}.{name}.weight'
            t=self.read(k,device)
            if t.shape!=shape or not torch.isfinite(t).all(): raise ValueError(k)
            out[name]=t.to(matrices) if t.ndim==2 else t.float()
        return out

@lru_cache(None)
def matrix(block,device,dtype):
    return genesis.hadamard(block,device,dtype)

def h(x,b):
    return (x.reshape(-1,b)@matrix(b,x.device,x.dtype)).view_as(x)

@lru_cache(None)
def signs(device):
    return genesis.signos(WIDTH).to(device=device,dtype=torch.float)

def rotate(x):
    return h(x*signs(x.device),512)

def unrotate(x):
    return h(x,512)*signs(x.device)

def norm(x,eps=1e-5):
    return x*torch.rsqrt(x.square().mean(-1,keepdim=True)+eps)

def transformed(w):
    result={}
    for group,names in GROUPS.items():
        for name in names:
            if group in ('up','qkvg'):
                g=w['input_layernorm' if group=='qkvg' else 'pre_feedforward_layernorm']+1
                result[name]=rotate(w[name]*g)
            else:
                result[name]=h(w[name],128 if group=='o' else 256)
    for k in ('post_attention_layernorm','post_feedforward_layernorm'):
        result[k]=1+w[k]
    return result

def rope(x,pos):
    angles=pos[...,None,None].float()*(500000.**(-torch.arange(64,device=x.device).float()/64))
    a,b=x.chunk(2,-1)
    c,s=angles.cos(),angles.sin()
    return torch.cat((a*c-b*s,b*c+a*s),dim=-1)

def reference(x,w,local,rotated=False,capture=None):
    """Independent, full precision reference. Input and output use native coordinates."""
    def lin(n,z):
        return F.linear(z,w[n])
    def record(group,a):
        if capture is not None: capture(group,a)
    def enter(z,key,group):
        a=norm(z)
        record(group,a if rotated else rotate(a))
        return a if rotated else a*(w[key]+1)
    def add(r,y,key):
        z=norm(y,1e-8)
        return r+(rotate(z*w[key]) if rotated else z*(w[key]+1))
    r=rotate(x) if rotated else x
    a=enter(r,'input_layernorm','qkvg')
    q,k,v=[lin('self_attn.'+key+'_proj',a).view(*a.shape[:-1],-1,128) for key in ('q','k','v')]
    q=norm(q)*3.87
    k=norm(k)
    pos=torch.arange(x.shape[-2],device=x.device)
    if local:
        q,k=rope(q,pos),rope(k,pos)
    mask=None
    if local and len(pos)>2048:
        d=pos[:,None]-pos[None,:]
        mask=(d>=0)&(d<2048)
    y=F.scaled_dot_product_attention(q.transpose(1,2),k.transpose(1,2),v.transpose(1,2),
        is_causal=mask is None,attn_mask=mask,enable_gqa=True).transpose(1,2).flatten(-2)
    y=y*lin('self_attn.gate_proj',a).sigmoid()
    record('o',h(y,128))
    r=add(r,lin('self_attn.o_proj',h(y,128) if rotated else y),'post_attention_layernorm')
    a=enter(r,'pre_feedforward_layernorm','up')
    y=F.silu(lin('mlp.gate_proj',a))*lin('mlp.up_proj',a)
    record('down',h(y,256))
    r=add(r,lin('mlp.down_proj',h(y,256) if rotated else y),'post_feedforward_layernorm')
    return unrotate(r) if rotated else r

class Hessians:
    def __init__(self):
        self.data={}
        self.count={}
    def add(self,key,a):
        x=a.flatten(0,-2).float()
        if key not in self.data:
            self.data[key]=x.T@x
            self.count[key]=len(x)
        else:
            self.data[key].addmm_(x.T,x)
            self.count[key]+=len(x)

def quantize(rot,hess):
    packed={}
    for group,names in GROUPS.items():
        H=hess.data[group]/hess.count[group]
        if not torch.isfinite(H).all(): raise ArithmeticError(group)
        for key in names:
            q,s=genesis.gptq(rot[key],H)
            if not (torch.isfinite(s)&(s>0)).all(): raise ArithmeticError(key)
            packed[key]=genesis.empaquetar(q,s)[:2]
    return packed

def dequant(packed,rot):
    result=rot.copy()
    for key,(p,s) in packed.items():
        dev=rot[key].device
        shift=torch.arange(0,32,4,dtype=torch.int,device=dev)
        q=((p.to(dev)[...,None]>>shift)&15)-8
        result[key]=genesis.dequant(q.flatten(1),s.to(dev))
    return result

def tp_shard(packed,group,rank,device):
    out=[]
    for field in (0,1):
        dim=0 if group in ('up','qkvg') else 1
        parts=[packed[key][field].chunk(2,dim)[rank] for key in GROUPS[group]]
        out.append(torch.cat(parts,dim).contiguous().to(device))
    return out
