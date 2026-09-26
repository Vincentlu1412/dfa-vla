"""Time an actual adapter including all work inside predict, excluding simulation."""
import argparse
import numpy as np
import torch
from pathlib import Path
from PIL import Image
from dfavla.adapters import load_dfa
from dfavla.core import write_json, file_hash, checked_action
from dfavla.diagnostics import measure_callable

def main():
    p=argparse.ArgumentParser()
    for name in ['factory','checkpoint','instruction','out']:
        p.add_argument('--'+name,required=True)
    source=p.add_mutually_exclusive_group(required=True)
    source.add_argument('--observation')
    source.add_argument('--frame')
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--repeats',type=int,default=50)
    a=p.parse_args()
    if Path(a.out).exists(): raise FileExistsError(a.out)
    if not torch.cuda.is_available(): raise RuntimeError('CUDA required')
    policy,manifest=load_dfa(a.factory,a.checkpoint,a.device)
    if a.observation:
        with np.load(a.observation,allow_pickle=False) as f: obs={k:f[k] for k in f.files}
        source_path=a.observation
    else:
        obs={'agentview_image':np.asarray(Image.open(a.frame).convert('RGB'))}
        source_path=a.frame
    if 'agentview_image' not in obs: raise ValueError('Missing raw agentview_image')
    def predict():
        policy.reset(seed=7,instruction=a.instruction)
        return checked_action(policy.predict(obs))
    with torch.inference_mode():
        torch.cuda.reset_peak_memory_stats()
        measurement=measure_callable(predict,repeats=a.repeats,synchronize=torch.cuda.synchronize)
    write_json(a.out,dict(gpu=torch.cuda.get_device_name(0),measurement=measurement,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),checkpoint=manifest,
        input_sha256=file_hash(source_path),scope='reset + raw observation to normalized action; no simulator',
        note='Fixed-frame synchronous diagnostic; also measure varied rollout frames. Adapter must not return cached actions.'))

if __name__=='__main__': main()
