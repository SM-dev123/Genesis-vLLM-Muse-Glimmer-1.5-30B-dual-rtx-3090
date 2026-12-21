"""Meta assistant projection packing and the rotated feature map."""
from pathlib import Path
import torch
from safetensors import safe_open
from package_weights import fc_rotate,empaquetar

def test():
    path=Path('/assistant/model.safetensors')
    with safe_open(str(path),framework='pt') as f:
        fc=f.get_tensor('fc.weight')
        q,s,shape,err=empaquetar(fc_rotate(fc))
        assert q.shape==(6656,4160) and s.shape==(6656,260) and err<.01
        assert torch.isfinite(s).all() and (s>0).all()
        w=f.get_tensor('layers.0.mlp.down_proj.weight')
        q,s,shape,err=empaquetar(w)
        assert shape==(6656,19968) and err<.02
        print('draft feature',tuple(q.shape),err,'down',tuple(q.shape),err,flush=True)

if __name__=='__main__':test()
