"""Separate selecting dictionary coordinates from conditioning their probabilities."""
import json
import sys
from pathlib import Path
import numpy as np
import torch

BASE=Path('/kaggle/working/clip-rank')
OUT=BASE/'gallery-concept-cover'
sys.path.insert(0,str(BASE/'latent-subject-inversion'))
from run import load, official_rows

@torch.inference_mode()
def main(split):
    torch.manual_seed(42)
    torch.set_num_threads(1)
    classes=json.loads((BASE/'classes.json').read_text())[split]
    if split=='tuberlin':
        from tu import read
        gallery,_,labels=read('photo',classes)
        query,flip,targets=read('sketch',classes)
        selected=json.loads((OUT/'tuberlin.json').read_text())['selected']
    else:
        gallery,_,labels,_=load('photo',classes)
        query,flip,targets,_=load('sketch',classes)
        selected=json.loads((OUT/f'inventory-{split}.json').read_text())['ids']['cover64']
    drawing,photo=[torch.load(BASE/f'{n}.pt',weights_only=True).cuda() for n in ('drawing','photo')]
    qp=100*(query@drawing.T)
    fp=100*(flip@drawing.T)
    gp=100*(gallery@photo.T)
    retained=(qp.softmax(1)[:,selected]+fp.softmax(1)[:,selected])/2
    conditioned=(qp[:,selected].softmax(1)+fp[:,selected].softmax(1))/2
    masked_gallery=gp.softmax(1)[:,selected]
    conditional_gallery=gp[:,selected].softmax(1)
    plans={'mask_only':(retained,masked_gallery),
           'gallery_conditioning':(retained,conditional_gallery),
           'query_conditioning':(conditioned,masked_gallery),
           'both_conditioning':(conditioned,conditional_gallery)}
    cutoff=200 if split=='sketchy_2' else len(gallery)
    levels=torch.linspace(.75,-.75,cutoff)
    ordered=torch.stack((levels,(1-levels.square()).sqrt()),1)
    unit=torch.tensor([[1.,0.]])
    results={}
    for name,(q,g) in plans.items():
        chunks=[]
        for first in range(0,len(query),128):
            last=min(first+128,len(query))
            chunks.append(official_rows(q[first:last]@g.T,labels,targets[first:last],split,unit,ordered))
        results[name]=np.concatenate(chunks)
        print(name,(results[name].mean(0,dtype=np.float64)*100).tolist(),flush=True)
    np.savez_compressed(OUT/f'ablation-rows-{split}.npz',**results)
    report=dict(split=split,queries=len(query),gallery=len(gallery),seed=42,
                vocabulary_locked=True,
                scores_percent={k:(v.mean(0,dtype=np.float64)*100).tolist() for k,v in results.items()})
    (OUT/f'ablation-{split}.json').write_text(json.dumps(report,indent=2))

if __name__=='__main__':main(sys.argv[1])
