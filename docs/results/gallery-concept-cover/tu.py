"""Evaluate the inventory size locked on Sketchy with all TU unseen queries."""
import json
import sys
from pathlib import Path
import numpy as np
import torch
BASE = Path('/kaggle/working/clip-rank')
OUT = BASE/'gallery-concept-cover'
sys.path.insert(0, str(BASE/'latent-subject-inversion'))
from run import official_rows
from gallery_concept_cover import concept_cover

def read(role, classes):
    parts = [torch.load(BASE/'tu-tuned'/f'tu-{role}-{h}.pt',weights_only=True) for h in range(4)]
    names = sum([p[0] for p in parts],[])
    order = sorted(range(len(names)),key=names.__getitem__)
    x = torch.cat([p[1] for p in parts])[order].cuda()
    flip = torch.cat([p[2] for p in parts])[order].float().cuda() if role=='sketch' else None
    labels = torch.tensor([classes.index(Path(names[i]).parent.name) for i in order])
    assert len(set(names))==len(names) and labels.unique().numel()==30
    return x,flip,labels

@torch.inference_mode()
def main(rank):
    torch.set_num_threads(1)
    torch.manual_seed(42)
    lock=json.loads((OUT/'tu-lock.json').read_text())
    assert lock['words']==64 and lock['TU_tuning'] is False
    classes=json.loads((BASE/'classes.json').read_text())['tuberlin']
    g,_,gy=read('photo',classes)
    q,f,qy=read('sketch',classes)
    assert (len(q),len(g))==(2130,27262)
    drawing,photo=[torch.load(BASE/f'{n}.pt',weights_only=True).cuda() for n in ('drawing','photo')]
    ql,fl,gl=100*(q@drawing.T),100*(f@drawing.T),100*(g@photo.T)
    selected,gains=concept_cover(gl,maximum=lock['words'])
    ids=np.arange(len(q))[rank::2]
    level=torch.linspace(.75,-.75,len(g))
    ordered=torch.stack((level,(1-level.square()).sqrt()),1)
    unit=torch.tensor([[1.,0.]])
    values={}
    for name,words in [('semantic',list(range(601))),('cover64',selected)]:
        x=(ql[:,words].softmax(1)+fl[:,words].softmax(1))/2
        y=gl[:,words].softmax(1)
        chunks=[]
        for first in range(0,len(ids),128):
            current=ids[first:first+128]
            chunks.append(official_rows(x[current]@y.T,gy,qy[current],'tuberlin',unit,ordered))
        values[name]=np.concatenate(chunks)
    np.savez_compressed(OUT/f'tu-rows-{rank}.npz',query_ids=ids,**values)
    report=dict(rank=rank,queries=len(ids),gallery=len(g),classes=30,selected=selected,gains=gains,
                scores_percent={k:(v.mean(0,dtype=np.float64)*100).tolist() for k,v in values.items()})
    (OUT/f'tu-{rank}.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True)

if __name__=='__main__':main(int(sys.argv[1]))
