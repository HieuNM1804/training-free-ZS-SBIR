"""Evaluator only, after scores are final. Never staged in the retrieval worker."""
from pathlib import Path
import re
import numpy as np

SOURCE_FIELDS=('rank','class_rank','source_wins','source_margin','class_margin','source_score','others','negatives','other_AP_credit','top10','class_top10','class_ties','relevant')

def links(photos,queries):
    table={(p.parent.name,p.stem):i for i,p in enumerate(photos)}
    assert len(photos)==len(table)==17100
    src=[table[(p.parent.name,re.sub(r'-[0-9]+$','',p.stem))] for p in queries]
    assert len(src)==14179 and len(set(src))==2500
    return src

def source_scores(raw,kd,order,rel,idx):
    assert rel[idx] and raw.shape==order.shape==kd.shape and len(rel)==raw.shape[1]
    R=int(rel.sum());assert R>1 and R<len(rel)
    original=rel[order];hit=order==idx
    assert (hit.sum(1)==1).all()
    src=hit.argmax(1)+1
    active=original&~hit
    s=np.nonzero(active)[1].reshape(len(active),R-1)+1
    own=(s<src[:,None]).sum(1)+1
    # Every AP term uses its original full-gallery rank and the full count R.
    auc=((np.arange(1,R)+(s>src[:,None]))/s).sum(1)/R
    own_scores=kd[:,rel];v=kd[:,idx,None]
    ties=(v==own_scores).sum(1)-1
    wins=((v>own_scores).sum(1)+.5*ties)/(R-1)
    correct=(raw[:,rel].sum(1,dtype=np.float64)-raw[:,idx])/(R-1)
    wrong=raw[:,~rel].mean(1,dtype=np.float64)
    assert (np.abs((1.-wins)*(R-1)-(own-1))<=.5*ties+1e-9).all()
    return np.column_stack((src,own,wins,raw[:,idx]-correct,correct-wrong,raw[:,idx],correct,wrong,auc,src<=10,own<=10,ties,np.full(len(src),R)))

MODES=('CLIP', 'FP', 'Qproj', 'P01', 'Psham', 'AR49', 'AR', 'Drop', 'Boost', 'ARq', 'ARp', 'Average', 'Cycle', 'QQ', 'QK', 'Identity', 'QQq', 'QQp', 'NP', 'Rebuilt', 'BoostQ', 'BoostP', 'DropQ', 'DropP')

def measure(raw,rel,idx):
    import torch
    u=torch.from_numpy(raw);kd=((u+1.)*.5).clamp(torch.finfo(u.dtype).eps,1.)
    order=kd.topk(len(rel),sorted=True).indices.numpy();k=kd.numpy()
    rng=np.random.default_rng([42,idx]);o=order[0];r=np.flatnonzero(rel[o])+1
    R=len(r);n=r-np.arange(1,R+1);L=np.minimum(n,16)
    i=np.repeat(np.arange(R),L);l=L[i];j=np.arange(len(i))-(L.cumsum()-L)[i]
    a=n[i]*j//l;b=n[i]*(j+1)//l
    pos=o[r[i]-1];neg=o[~rel[o]][rng.integers(a,b)];w=(b-a)/(R*r[i]);assert abs(w.sum()-(n/r).mean())<1.e-9
    d=k[:,pos]-k[:,neg];v=raw[:,pos].astype(float)-raw[:,neg];assert (d[0]<=0).all()
    # The wrong photo precedes the correct one in CLIP order. Split KD ties.
    E=d[0]<0
    res=np.zeros((8,len(raw),6));ones=np.ones_like(d)
    for z,g in enumerate((E,d[0]==0,E&(r[i]<=200),E&(r[i]>200)&(r[i]<=1000),E&(r[i]>1000))):
        for col,val in enumerate((ones,d>0,d==0,v,v>0,v==0)):res[z,:,col]=val@(w*g)
    # Exact raw margin averaged across all positive-negative pairs.
    res[5,:,0]=raw[:,rel].mean(1,dtype=float)-raw[:,~rel].mean(1,dtype=float)
    res[6,:,0]=(d>0)@w
    res[7]=source_scores(raw,k,order,rel,idx)[:,[0,1,2,3,4,8]]
    return res
