"""Layer streaming Glimmer BF16 -> rotated W4 GPTQ, pipelined over both GPUs.

GPU 0 propagates the BF16 activation stream and accumulates Hessians in the
served (rotated) bases. GPU 1 solves GPTQ for the previous layer meanwhile,
the same split as Genesis's calibrar/cuantizar processes. Each layer starts
as soon as its shard is downloaded and SHA256 verified.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import hashlib
import json
import os
import time
import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from weights import (WIDTH,Hessians,Target,transformed,rotate,reference,norm,h,
                     quantize,dequant,rope)
from smoke import error

TEST_LAYERS=(0,3,10,51)
CHECKPOINT_EVERY=int(os.environ.get('GLIMMER_CHECKPOINT_EVERY','13'))
STOP_AFTER=int(os.environ.get('GLIMMER_STOP_AFTER_CHECKPOINT','0'))  # resume test only

def teacher(x,w,local,stats,probe=None):
    from vllm.vllm_flash_attn import flash_attn_varlen_func
    # Glimmer's pre and post norms have different gains and epsilons.
    def linear(z,key):
        return F.linear(z,w[key])
    def peak(name,t):
        if probe is not None:
            probe[name]=max(probe.get(name,0.),float(t.abs().amax()))
    def enter(z,key,group):
        a=norm(z.float())
        if stats is not None:stats.add(group,rotate(a))
        return (a*(1+w[key])).bfloat16()
    def finish(r,z,key):
        return r+(norm(z.float(),1e-8)*(1+w[key])).bfloat16()
    if probe is not None: peak('residual',rotate(x.float()))
    a=enter(x,'input_layernorm','qkvg')
    q,k,v,g=[linear(a,'self_attn.'+key+'_proj') for key in ('q','k','v','gate')]
    for t in (q,k,v,g): peak('qkvg',t)
    q=norm(q.view(len(a),-1,128).float())*3.87
    k=norm(k.view(len(a),-1,128).float())
    v=v.view(len(a),-1,128)
    pos=torch.arange(len(a),device=x.device)
    if local:q,k=rope(q,pos),rope(k,pos)
    cu=torch.tensor([0,len(x)],device=x.device,dtype=torch.int32)
    y=flash_attn_varlen_func(q.bfloat16(),k.bfloat16(),v,max_seqlen_q=len(x),
        max_seqlen_k=len(x),cu_seqlens_q=cu,cu_seqlens_k=cu,causal=True,
        window_size=[2047,0] if local else [-1,-1],fa_version=2)
    y=y.view(len(a),-1)*g.sigmoid()
    if stats is not None:stats.add('o',h(y.float(),128))
    o=linear(y,'self_attn.o_proj')
    peak('attention',o)
    r=finish(x,o,'post_attention_layernorm')
    a=enter(r,'pre_feedforward_layernorm','up')
    gate,up=linear(a,'mlp.gate_proj'),linear(a,'mlp.up_proj')
    peak('gate_up',gate)
    peak('gate_up',up)
    y=F.silu(gate)*up
    if stats is not None:stats.add('down',h(y.float(),256))
    d=linear(y,'mlp.down_proj')
    peak('mlp',d)
    out=finish(r,d,'post_feedforward_layernorm')
    if probe is not None: peak('residual',rotate(out.float()))
    return out

def corpus(work,examples):
    def load(name,size,expected):
        file=work/f'glimmer-{name}.npy'
        if hashlib.sha256(file.read_bytes()).hexdigest()!=expected:
            raise ValueError(f'wrong token corpus {name}')
        a=np.load(file,allow_pickle=False)
        if a.shape!=(size,4096) or a.min()<0 or a.max()>=202048:raise ValueError(name)
        return torch.from_numpy(a)
    a=load('calib',256,'ff2363a603dad1d16bf66f78e887a9c2bc8dd94cbf414f3987761ac69842ba69')
    b=load('holdout',8,'1094dccc60c3beb636999d47b0cd82be183ca1effe564e2b6c9deaf64a8fd9f1')
    return torch.cat([a[:examples],b])

def inputs(t,ids):
    t.require(['model.language_model.embed_tokens.weight'])
    x=torch.empty(*ids.shape,WIDTH,device='cuda:0',dtype=torch.bfloat16)
    emb=t.read('model.language_model.embed_tokens.weight','cuda:0')
    for i,seq in enumerate(ids):
        x[i]=norm(emb[seq.to('cuda:0')].float()).bfloat16()
    return x

def calibrate(i,t,x,examples):
    """GPU 0: BF16 teacher pass of layer i over all sequences, in place."""
    local=i%4!=3
    t.require(t.layer_keys(i))
    w=t.layer(i,'cuda:0',matrices=torch.bfloat16)
    hs=Hessians()
    probe={}
    held=x[examples].clone()
    start=time.monotonic()
    for j in range(len(x)):
        y=teacher(x[j],w,local,hs if j<examples else None,probe if j>=examples else None)
        x[j].copy_(y)
    if not torch.isfinite(x[examples:]).all(): raise FloatingPointError(f'layer {i}')
    return dict(layer=i,local=local,count=hs.count.copy(),
                hessians={k:v.cpu() for k,v in hs.data.items()},
                held_in=held.cpu(),held_out=x[examples].cpu(),probe=probe,
                teacher_seconds=round(time.monotonic()-start,1))

@torch.inference_mode()
def solve(job,t,out,dev='cuda:1'):
    """GPU 1 (convert_dp.py: GPU 0): GPTQ of one layer in the served bases, then measure and write it."""
    i,local=job['layer'],job['local']
    start=time.monotonic()
    w=t.layer(i,dev)
    rot=transformed(w)
    sample=job['held_in'][None,:128].to(dev,torch.float32)
    target=reference(sample,w,local)
    rotation=error(reference(sample,rot,local,True),target,1e-4)
    del w
    hs=Hessians()
    hs.count=job['count']
    hs.data={k:v.to(dev) for k,v in job['hessians'].items()}
    job['hessians']=None
    pack=quantize(rot,hs)
    del hs
    approx=dequant(pack,rot)
    held_in=job['held_in'][None].to(dev,torch.float32)
    held_out=job['held_out'][None].to(dev,torch.float32)
    served=reference(held_in,approx,local,True)
    # Genesis error_local: relative to what the layer adds to the residual.
    local_error=float((served-held_out).norm()/(held_out-held_in).norm())
    del held_in,held_out,served
    tensors={}
    prefix=f'model.language_model.layers.{i}.'
    for key,(p,s) in pack.items():
        name=prefix+key
        tensors[name+'.weight_packed']=p
        tensors[name+'.weight_scale']=s
        tensors[name+'.weight_shape']=torch.tensor([p.size(0),p.size(1)*8])
    for key in ('post_attention_layernorm','post_feedforward_layernorm'):
        tensors[prefix+key+'.weight']=(rot[key]-1).bfloat16().cpu()
    for key in ('input_layernorm','pre_feedforward_layernorm'):
        tensors[prefix+key+'.weight']=torch.zeros(WIDTH,dtype=torch.bfloat16)
    path=out/f'layer-{i:02}.safetensors'
    save_file(tensors,str(path)+'.tmp',metadata={'format':'pt','rotation':'glimmer-h512-v1'})
    Path(str(path)+'.tmp').rename(path)
    if i in TEST_LAYERS:
        q=reference(sample,approx,local,True)
        save_file({'x':sample.cpu(),'reference':target.cpu(),'w4':q.cpu()},str(out/f'test-{i}.safetensors'))
    torch.cuda.empty_cache()
    return dict(layer=i,rotation=rotation,local_error=round(local_error,5),
                peaks={k:round(v,1) for k,v in job['probe'].items()},
                teacher_seconds=job['teacher_seconds'],solve_seconds=round(time.monotonic()-start,1))

def save_state(out,x,next_layer):
    mm=np.lib.format.open_memmap(out/'state.tmp.npy',mode='w+',dtype=np.int16,shape=tuple(x.shape))
    for s in range(len(x)):
        mm[s]=x[s].view(torch.int16).cpu().numpy()
    mm.flush()
    del mm
    (out/'state.tmp.npy').rename(out/'state.npy')
    (out/'state.json').write_text(json.dumps({'next_layer':next_layer})+'\n')

def load_state(out,shape):
    mm=np.load(out/'state.npy',mmap_mode='r')
    if mm.shape!=tuple(shape): raise ValueError('state shape')
    x=torch.empty(shape,dtype=torch.bfloat16,device='cuda:0')
    for s in range(shape[0]):
        x[s]=torch.from_numpy(np.array(mm[s])).view(torch.bfloat16).to('cuda:0')
    return x,json.loads((out/'state.json').read_text())['next_layer']

@torch.inference_mode()
def main(args):
    if not 1<=args.layers<=52 or not 1<=args.examples<=256:raise ValueError('invalid calibration size')
    if args.preview and args.layers-args.start>4:raise ValueError('preview is limited to four layers')
    work=Path('/work')
    out=work/args.name
    if out.parent!=work:raise ValueError('output name')
    t=Target('/bf16',preview=args.preview,wait=not args.preview)
    ids=corpus(work,args.examples)
    first=0
    manifest={'revision':t.manifest['revision'],'preview':args.preview,'examples':args.examples,'layers':[]}
    if args.resume and (out/'state.json').exists():
        x,first=load_state(out,(len(ids),4096,WIDTH))
        manifest=json.loads((out/'measurements.json').read_text())
        manifest['layers']=[m for m in manifest['layers'] if m['layer']<first]
        if [m['layer'] for m in manifest['layers']]!=list(range(manifest.get('start',0),first)):raise ValueError('resume gap')
        print('resuming at layer',first,flush=True)
    else:
        out.mkdir(exist_ok=False)
        x=inputs(t,ids)
        if args.start:
            if not args.preview:raise ValueError('--start is a pipeline test option')
            first=args.start
        manifest['start']=first
    def record(result):
        manifest['layers'].append(result)
        manifest['layers'].sort(key=lambda m:m['layer'])
        (out/'measurements.json').write_text(json.dumps(manifest,indent=2)+'\n')
        print(json.dumps(result),flush=True)
    with ThreadPoolExecutor(1,initializer=lambda:torch.cuda.set_device(1)) as pool:
        pending=None
        for i in range(first,args.layers):
            job=calibrate(i,t,x,args.examples)
            if pending is not None: record(pending.result())
            pending=pool.submit(solve,job,t,out)
            if (i+1)%CHECKPOINT_EVERY==0 and i+1<args.layers and (not args.preview or 'GLIMMER_CHECKPOINT_EVERY' in os.environ):
                record(pending.result())
                pending=None
                save_state(out,x,i+1)
                if STOP_AFTER==i+1:raise SystemExit('stopped after checkpoint (resume test)')
        if pending is not None: record(pending.result())
    save_file({'hidden':x[args.examples:].cpu(),'ids':ids[args.examples:].contiguous()},
              str(out/'heldout-final.safetensors'),metadata={'layers':str(args.layers),'basis':'native'})
    for f in ('state.npy','state.json'):
        (out/f).unlink(missing_ok=True)
    print('Converted',args.layers,'layers, preview',args.preview,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--examples',type=int,default=256)
    p.add_argument('--layers',type=int,default=4)
    p.add_argument('--preview',action='store_true')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--start',type=int,default=0,help='preview only: first layer, fed with embeddings')
    p.add_argument('--name',required=True)
    main(p.parse_args())
