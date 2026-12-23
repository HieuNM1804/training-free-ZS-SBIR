"""End-to-end Ext-1 verification. Labels and reference AP are evaluation-only."""
from pathlib import Path
import torch,numpy as np
from . import rgb_inference as api,refine_descriptor as rd
from experiments.ext1_visual_error_audit import capture as io
from experiments.text_visual_fusion.evaluate import batched_metrics

class Files:
    def __init__(self,paths):self.paths=paths
    def __len__(self):return len(self.paths)
    def __getitem__(self,i):return api.pixels(io.CACHE/'pixels'/self.paths[i])

@torch.inference_mode()
def evaluate(ck,tag):
    model=api.FrozenRGB(ck,tag);q,g=io.paths();checks=[]
    dim=33121 if tag=='z' else 131328
    G=torch.empty(len(g),dim,device='cuda');scores=[]
    for role,paths in [('photo',g),('sketch',q)]:
        n=0
        for b in io.threaded_batches(Files(paths),64,3,True):
            e=model(b,role)
            if n==0:
                u=model(b[0],role);t=model(b.flip(0),role).flip(0)
                diff=[float((u-e[0]).abs().max()),float((t-e).abs().max())]
                print(tag,role,diff,flush=True);checks.append(diff)
            if role=='photo':G[n:n+len(b)]=e
            else:scores.append((e@G.T).cpu())
            n+=len(b)
            if n%4096==0 or n==len(paths):print(tag,role,n,flush=True)
        assert n==len(paths)
    _,label,s=io.labels();y=label[s];out=[];n=0
    for v in scores:
        assert torch.isfinite(v).all()
        out.append(batched_metrics(v,y[n:n+len(v)],label,0,100));n+=len(v)
    x=torch.cat(out).double().numpy();print(tag,x.mean(0),flush=True)
    return x,checks

@torch.inference_mode()
def run():
    io.setup();torch.set_num_threads(3)
    ck=next(Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt'))
    a,b=zip(*(evaluate(ck,t) for t in ('R','z')))
    np.savez_compressed(io.OUT/'role_rgb_api.npz',x=np.stack(a),diff=np.stack(b),ck=io.sha(ck),code=io.sha(__file__),api=io.sha(api.__file__),rd=io.sha(rd.__file__),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
