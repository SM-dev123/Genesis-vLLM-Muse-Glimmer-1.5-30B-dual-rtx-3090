"""Write a paired Glimmer-specific Genesis checkpoint from verified sources only."""
import hashlib
import json
from pathlib import Path
import shutil
import sys
import torch
from safetensors.torch import save_file, load_file
from safetensors import safe_open
from weights import Target, ROOT, GENESIS, WIDTH, genesis, rotate, GROUPS

sys.path.insert(0,str(GENESIS/'entrenamiento/dflash2'))
from cuantizar_rtn import empaquetar, OBJETIVO

DRAFT_SHA='8efd4ed1bdafd9f0b606a58a5c6d7fe36ae56cc0b64989140a0c5f1a8cbeecfa'
# full.sh runs packaging without GPUs. The boundary rotations are exact fp32 either way.
DEV='cuda' if torch.cuda.is_available() else 'cpu'

def qconfig(ignore):
    return {'quant_method':'compressed-tensors','format':'pack-quantized',
        'config_groups':{'group_0':{'targets':['Linear'],'format':'pack-quantized',
          'weights':{'num_bits':4,'type':'int','symmetric':True,'strategy':'group',
              'group_size':128,'dynamic':False,'observer':'memoryless_minmax'},
          'input_activations':None,'output_activations':None}},
        'ignore':ignore,'quantization_status':'compressed','kv_cache_scheme':None}

def write_json(path,d):
    with path.open('x') as out: json.dump(d,out,indent=2,allow_nan=False)

def metadata(g):
    return {'version':'glimmer-h512-v1','bloque':512,'semilla':genesis.SEMILLA,
            'signos':genesis.signos(WIDTH).tolist(),'g_final':g.tolist(),
            'had_entrada':{'self_attn.o_proj':128},'bloque_down':256,
            'post_gain_before_rotation':True,
            # lm_head native W, final norm keeps g: the served model un-rotates and scales the head
            # input. Folding g into a rotated head made the shared DFlash2 draft divide by g (min 1.9e-5).
            'cabeza':'nativa'}

def fc_rotate(x):
    """DFlash2 fc reads five target hidden states, each now in the rotated basis.
    Absorb R into each 6656-column block (Genesis rotar_borrador: W_c @ Rt)."""
    assert x.shape==(WIDTH,WIDTH*5)
    out=torch.empty_like(x)
    for c in range(5):
        cols=slice(c*WIDTH,(c+1)*WIDTH)
        for r0 in range(0,WIDTH,1024):
            out[r0:r0+1024,cols]=rotate(x[r0:r0+1024,cols].float()).to(x.dtype)
    return out

@torch.inference_mode()
def assistant(src,dst,g,expect_sha=DRAFT_SHA):
    """BF16 DFlash2 draft (Meta's assistant, or a retuned one from draft_train.py) -> served draft:
    fc rotated for the target's residual basis, RTN W4A16 g128, genesis_rotacion for PN149."""
    cfg=json.loads((src/'config.json').read_text())
    if cfg['dflash_config']['target_layer_ids']!=[1,13,25,37,49]:raise ValueError('tap mismatch')
    model=src/'model.safetensors'
    import time
    while not model.exists():
        print('waiting for the assistant download',flush=True)
        time.sleep(30)
    if expect_sha:
        with model.open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=expect_sha: raise ValueError('draft SHA')
    dst.mkdir(exist_ok=False)
    output={}
    matrix_count=0
    with safe_open(str(model),framework='pt') as f:
        for name in f.keys():
            w=f.get_tensor(name)
            if OBJETIVO.match(name):
                if name=='fc.weight':w=fc_rotate(w)
                p,s,shape,err=empaquetar(w)
                if not (torch.isfinite(s)&(s>0)).all() or not 0<=err<1:raise ArithmeticError(name)
                for key,val in zip(('weight_packed','weight_scale','weight_shape'),(p,s,shape)):
                    output[name[:-6]+key]=val
                matrix_count+=1
            else:
                output[name]=w.contiguous()
        if matrix_count!=36:raise ValueError(matrix_count)
        save_file(output,str(dst/'model.safetensors'),metadata={'format':'pt'})
    cfg['genesis_rotacion']=metadata(g)
    cfg['quantization_config']=qconfig(['lm_head','candidate_selector.hidden_projection',
        *[f'layers.{i}.{kind}_conv.kernel_projection' for i in range(5) for kind in ('attention','mlp')]])
    write_json(dst/'config.json',cfg)
    for name in ['LICENSE','USAGE_POLICY.md']:
        if (src/name).exists():shutil.copyfile(src/name,dst/name)

@torch.inference_mode()
def assemble(src,dst):
    # src is a fully verified Target. Preview trials can never be packaged.
    m=json.loads((dst/'measurements.json').read_text())
    # Earlier data-parallel manifests omitted preview. convert_dp.py always reads verified shards.
    full_conversion = (m.get('preview') is False or
                       ('preview' not in m and m.get('converter') == 'convert_dp.py'))
    if src.preview or not full_conversion or m['revision']!=src.manifest['revision'] or m['examples']!=256:
        raise ValueError('release input mismatch')
    if [v['layer'] for v in m['layers']]!=list(range(52)):
        raise ValueError('incomplete conversion')
    index={}
    total=0
    for i in range(52):
        name=f'layer-{i:02}.safetensors'
        with safe_open(str(dst/name),framework='pt') as f:
            if len(f.keys())!=28:raise ValueError(name)
            for k in f.keys():
                if not k.startswith(f'model.language_model.layers.{i}.'):raise ValueError(k)
                index[k]=name
                t=f.get_tensor(k)
                total+=t.numel()*t.element_size()
    g=src.read('model.language_model.norm.weight','cpu').float()
    # Final norm (plain gain, unlike the sandwich norms) and lm_head stay native ('cabeza': 'nativa').
    rest={}
    for k in src.map:
        if k.startswith('model.language_model.layers.'):continue
        x=src.read(k,'cpu')
        if k=='model.language_model.embed_tokens.weight':
            x=x.clone()
            for chunk in x.split(4096):
                chunk.copy_(rotate(chunk.to(DEV).float()).bfloat16().cpu())
        elif k=='model.vision_projection.weight':
            assert x.shape[0]==WIDTH
            x=rotate(x.T.to(DEV).float()).T.contiguous().bfloat16().cpu()
        rest[k]=x
        total+=x.numel()*x.element_size()
        index[k]='boundary.safetensors'
    save_file(rest,str(dst/'boundary.safetensors'),metadata={'format':'pt'})
    cfg=json.loads((src.path/'config.json').read_text())
    cfg['genesis_rotacion']=metadata(g)
    cfg['quantization_config']=qconfig(['lm_head','re:.*vision.*'])
    write_json(dst/'model.safetensors.index.json',{'weight_map':index,'metadata':{'total_size':total}})
    for file in ('tokenizer.json','tokenizer_config.json','processor_config.json',
                 'chat_template.jinja','generation_config.json','LICENSE','USAGE_POLICY.md'):
        shutil.copyfile(src.path/file,dst/file)
    write_json(dst/'config.json',cfg)

def load_layer(directory,i):
    data=load_file(directory/f'layer-{i:02}.safetensors')
    prefix=f'model.language_model.layers.{i}.'
    packed={}
    for group in GROUPS.values():
        for key in group:
            for field,suffix in [('p','weight_packed'),('s','weight_scale')]:
                packed[key+'.'+field]=data[prefix+key+'.'+suffix]
    for key in ('post_attention_layernorm','post_feedforward_layernorm'):
        packed[key]=data[prefix+key+'.weight'].float()+1
    return packed

def norm_gain(path):
    """g_final from its own SHA-verified shard. A full Target scan would re-hash all 55 GB."""
    root=Path(path)
    key='model.language_model.norm.weight'
    shard=json.loads((root/'model.safetensors.index.json').read_text())['weight_map'][key]
    meta=json.loads((ROOT/'target.json').read_text())['shards'][shard]
    with (root/shard).open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=meta['sha256']: raise ValueError('checksum '+shard)
    with safe_open(str(root/shard),framework='pt') as f:
        return f.get_tensor(key).float()

if __name__=='__main__':
    dest=Path(sys.argv[1])
    if sys.argv[2]=='target':
        assemble(Target('/bf16'),dest)
    elif sys.argv[2]=='draft':
        assistant(Path('/assistant'),dest,norm_gain('/bf16'))
    elif sys.argv[2]=='retuned':
        # package_weights.py /work/draft-ft-w4 retuned /work/draft-ft : a retrained DFlash2 draft (BF16)
        assistant(Path(sys.argv[3]),dest,norm_gain('/bf16'),expect_sha=None)
    else:raise ValueError('target, draft or retuned')
