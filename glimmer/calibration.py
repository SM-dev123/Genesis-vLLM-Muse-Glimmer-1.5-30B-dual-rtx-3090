"""Reproduce the Genesis public-trajectory calibration method using Glimmer's template."""
import hashlib
import json
import random
from pathlib import Path
import numpy as np
from jinja2 import TemplateError
from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer
import pyarrow.parquet as pq

CORPUS='14048dd1fcd22ce094b6e85f8a38f223a9ef1327031aaaad052804870212efa1'
def reject(message):
    raise TemplateError(message)

def samples(path,seed=20260924):
    with path.open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==CORPUS
    pf=pq.ParquetFile(path)
    rng=random.Random(seed)
    order=list(range(pf.num_row_groups))
    rng.shuffle(order)
    for group in order:
        for batch in pf.iter_batches(batch_size=8,row_groups=[group],columns=['repo','trajectory','tools']):
            rows=batch.to_pylist()
            rng.shuffle(rows)
            for row in rows:
                yield row

def clean(obj):
    if isinstance(obj,dict): return {k:clean(v) for k,v in obj.items() if v is not None}
    if isinstance(obj,list): return [clean(v) for v in obj]
    return obj

def main():
    # /work inside sandbox.sh, glimmer/work on the host (needs: pip install pyarrow tokenizers jinja2 numpy)
    root=Path('/work') if Path('/work').is_dir() else Path(__file__).resolve().parent/'work'
    tok=Tokenizer.from_file(str(root/'tokenizer.json'))
    source=(root/'chat_template.jinja').read_text().replace(' generation ',' if true ').replace(' endgeneration ',' endif ')
    env=ImmutableSandboxedEnvironment(trim_blocks=True,lstrip_blocks=True,extensions=['jinja2.ext.loopcontrols'])
    env.filters['tojson']=lambda v,**kw:json.dumps(v,ensure_ascii=False,**kw)
    env.globals['raise_exception']=reject
    template=env.from_string(source)
    seen=set()
    data=[]
    rng=random.Random(42)
    for row in samples(root/'trajectories.parquet'):
        if row['repo'] in seen:continue
        msgs=clean(row['trajectory'])
        ends=[i for i,m in enumerate(msgs) if i>=2 and m['role']=='assistant']
        if not ends:continue
        try:
            for m in msgs:
                m.setdefault('content','')
                for t in m.get('tool_calls',[]):
                    f=t['function']
                    if isinstance(f.get('arguments'),str):
                        f['arguments']=json.loads(f['arguments'])
            tools=clean(row['tools'] or [])
            stop=rng.choice(ends[len(ends)//2:])
            rendered=template.render(messages=msgs[:stop+1],tools=tools,bos_token=tok.id_to_token(200000),
                current_date='2026-12-20',add_generation_prompt=False)
            ids=tok.encode(rendered,add_special_tokens=False).ids
        except (json.JSONDecodeError,TemplateError):continue
        if len(ids)<4096:continue
        assert ids[0]==200000 and min(ids)>=0 and max(ids)<202048
        data.append(ids[-4096:])
        seen.add(row['repo'])
        if len(data)%32==0:print(len(data),flush=True)
        if len(data)==264:break
    if len(data)!=264: raise ValueError(f'only {len(data)} usable examples')
    np.save(root/'glimmer-calib.npy',np.array(data[:256],dtype=np.int32))
    np.save(root/'glimmer-holdout.npy',np.array(data[256:],dtype=np.int32))

if __name__=='__main__':main()
