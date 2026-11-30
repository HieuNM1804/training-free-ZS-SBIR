"""Preserve canonical KD metrics; separate admissible oracle and bound."""
import torch
from data import _retrieval_metrics

def evaluate_scores(scores,ql,gl,split):
    cutoff=200 if split=='sketchy_2' else len(gl)
    levels=torch.linspace(.75,-.75,cutoff)
    ordered=torch.stack((levels,(1-levels.square()).sqrt()),1)
    unit=torch.tensor([[1.,0.]]);aps=[];ps=[];bound=[]
    for i,row in enumerate(scores):
        rank=row.argsort(descending=True)[:cutoff].cpu()
        ap,p,_,_=_retrieval_metrics(unit,ordered,ql[i:i+1],gl[rank],split)
        aps.append(float(ap));ps.append(float(p))
        relevant=(gl[rank]==ql[i]);count=relevant.cumsum(0)
        hit_precision=count.double()/torch.arange(1,cutoff+1)
        cumulative=(hit_precision*relevant).cumsum(0)
        prefix=cumulative/count.clamp_min(1)
        bound.append(float(prefix[relevant].max()) if relevant.any() else 0.)
    return torch.tensor(aps),torch.tensor(ps),torch.tensor(bound)

def extreme_scores(original,flipped,ql,gl):
    relevant=ql[:,None].to(original.device)==gl[None].to(original.device)
    return torch.where(relevant,torch.maximum(original,flipped),torch.minimum(original,flipped))

def optimistic_bound(scores,ql,gl,split):
    values=[]
    for i,row in enumerate(scores):
        relevant=(gl==ql[i]).to(row.device)
        tie_order=relevant.int().argsort(descending=True,stable=True)
        order=tie_order[row[tie_order].argsort(descending=True,stable=True)]
        cutoff=200 if split=='sketchy_2' else len(gl)
        hits=relevant[order[:cutoff]];count=hits.cumsum(0)
        cumulative=(count.double()/torch.arange(1,cutoff+1,device=row.device)*hits).cumsum(0)
        if split=='sketchy_2':
            prefix=cumulative/count.clamp_min(1)
            value=prefix[hits].max() if hits.any() else row.new_tensor(0.)
        else:value=cumulative[-1]/relevant.sum()
        values.append(float(value))
    return torch.tensor(values)

def verify_synthetic():
    # Canonical AP@200 can fall when one more late positive enters top 200.
    ql=torch.tensor([0]);gl=torch.ones(202,dtype=torch.long);gl[:10]=0;gl[-1]=0
    native=torch.arange(202,0,-1,dtype=torch.float32)[None]
    changed=native.clone();changed[0,-1]=3.5
    a,_,_=evaluate_scores(native,ql,gl,'sketchy_2')
    b,_,u=evaluate_scores(changed,ql,gl,'sketchy_2')
    assert a>b and u>=a,(a,b,u)
    return dict(native_ap=float(a[0]),raised_positive_ap=float(b[0]),relaxed_prefix_bound=float(u[0]))
