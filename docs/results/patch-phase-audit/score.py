"""Measure translation sensitivity and retrieval with the original KD evaluator."""
import json
import sys
from pathlib import Path
import numpy as np
import torch

BASE=Path('/kaggle/working/clip-rank')
OUT=BASE/'patch-phase-audit'
sys.path.insert(0,str(BASE/'latent-subject-inversion'))
from run import load,official_rows

def views(role,ids):
    parts=[torch.load(OUT/f'{role}-{h}.pt',weights_only=True) for h in range(4)]
    names=sum([part['names'] for part in parts],[])
    order=sorted(range(len(names)),key=names.__getitem__)
    return torch.cat([part['features'] for part in parts])[order][ids].cuda().float()

@torch.inference_mode()
def main(split):
    torch.manual_seed(42)
    torch.set_num_threads(1)
    classes=json.loads((BASE/'classes.json').read_text())[split]
    gallery,_,labels,gi=load('photo',classes)
    query,flip,targets,qi=load('sketch',classes)
    qv,gv=views('sketch',qi),views('photo',gi)
    draw,photo=[torch.load(BASE/f'{n}.pt',weights_only=True).cuda() for n in ('drawing','photo')]
    qp=(100*(qv@draw.T)).softmax(-1)
    gp=(100*(gv@photo.T)).softmax(-1)
    original=(100*(query@draw.T)).softmax(-1)
    reflected=(100*(flip@draw.T)).softmax(-1)
    native_gallery=(100*(gallery@photo.T)).softmax(-1)
    stability={}
    for role,value in [('sketch',qp),('photo',gp)]:
        reference=value[:,0]
        stability[role]={}
        for position,shift in enumerate((-16,16,32),1):
            current=value[:,position]
            divergence=(reference*(reference.clamp_min(1e-20).log()-current.clamp_min(1e-20).log())).sum(-1)
            stability[role][str(shift)]=dict(top_word_change=float(current.argmax(-1).ne(reference.argmax(-1)).float().mean()),mean_kl=float(divergence.mean()))
    plans={'semantic':(original+reflected)/2,'original_only':qp[:,0],
           'half_patch':qp[:,2],'full_patch':qp[:,3],
           'phase_mean':qp[:,:3].mean(1)}
    cutoff=200 if split=='sketchy_2' else len(gallery)
    level=torch.linspace(.75,-.75,cutoff)
    ordered=torch.stack((level,(1-level.square()).sqrt()),1)
    unit=torch.tensor([[1.,0.]])
    results={}
    for name,q in plans.items():
        chunks=[]
        for first in range(0,len(q),128):
            last=min(first+128,len(q))
            chunks.append(official_rows(q[first:last]@native_gallery.T,labels,targets[first:last],split,unit,ordered))
        results[name]=np.concatenate(chunks)
        print(name,(results[name].mean(0,dtype=np.float64)*100).tolist(),flush=True)
    np.savez_compressed(OUT/f'rows-{split}.npz',query_ids=qi,**results)
    report=dict(split=split,queries=len(query),gallery=len(gallery),seed=42,diagnostic_only=True,stability=stability,scores_percent={k:(v.mean(0,dtype=np.float64)*100).tolist() for k,v in results.items()})
    (OUT/f'{split}.json').write_text(json.dumps(report,indent=2))

if __name__=='__main__':main(sys.argv[1])
