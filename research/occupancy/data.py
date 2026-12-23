"""Kaggle-only access to the existing frozen features and canonical evaluator."""
import json,sys
from pathlib import Path
import torch
BASE=Path('/kaggle/working/clip-rank')
CACHE=BASE/'sketchy'
CK='/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt'
sys.path.insert(0,str(BASE))
from kd_eval import _retrieval_metrics

def load(role,classes):
    parts=[torch.load(CACHE/f'tu-{role}-{h}.pt',weights_only=True) for h in range(4)]
    names=sum([p[0] for p in parts],[])
    selected=[i for i,n in enumerate(names) if Path(n).parent.name in classes]
    labels=torch.tensor([classes.index(Path(names[i]).parent.name) for i in selected])
    feature=torch.cat([p[1].float() for p in parts])[selected]
    if role=='sketch': feature=torch.stack((feature,torch.cat([p[2].float() for p in parts])[selected]),dim=1)
    paths=[str(CACHE/'input'/role/Path(names[i]).parent.name/Path(names[i]).name) for i in selected]
    return paths,labels,feature

def evaluate(q,g,ql,gl,dataset):
    # Preserve raw dot-product ranking; the canonical evaluator uses cosine.
    ap=[];precision=[]
    cutoff=200 if dataset=='sketchy_2' else len(g)
    levels=torch.linspace(.75,-.75,cutoff)
    ordered=torch.stack((levels,(1-levels.square()).sqrt()),dim=1)
    unit=torch.tensor([[1.,0.]])
    for start in range(0,len(q),128):
        ranks=(q[start:start+128]@g.T).argsort(dim=1,descending=True)[:,:cutoff].cpu()
        for offset,rank in enumerate(ranks):
            i=start+offset
            a,p,_,_=_retrieval_metrics(unit,ordered,ql[i:i+1],gl[rank],dataset)
            ap.append(float(a));precision.append(float(p))
    return torch.tensor(ap),torch.tensor(precision)

def summary(ap,precision,base=None):
    out={'mAP':100*ap.mean().item(),'precision':100*precision.mean().item()}
    if base is not None:
        delta=100*(ap-base)
        out.update(delta_mAP=delta.mean().item(),paired_se=delta.std().item()/len(delta)**.5,
                   improved=int((delta>1e-5).sum()),harmed=int((delta< -1e-5).sum()))
    return out
