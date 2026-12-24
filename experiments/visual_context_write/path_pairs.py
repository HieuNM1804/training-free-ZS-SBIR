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

MODES=('CLIP','FP','Qproj','P10','PA11','P00','P01','P10direct','Psham','Pangle','Q00','Q01','Q10direct','B00','B01','B10direct')

def contrast(raw,kd,order,rel,idx):
    out=np.zeros((16,9,len(SOURCE_FIELDS)),np.float64)
    out[:,0]=source_scores(raw,kd,order,rel,idx)
    fp=order[1];a=rel[fp];r=np.arange(len(fp))
    prev=np.maximum.accumulate(np.where(a,-1,r))
    pos=np.flatnonzero(a & (r>=200) & (prev>=0))
    i=fp[pos];j=fp[prev[pos]]
    m=raw[:,i].astype('d')-raw[:,j].astype('d')
    sign=(kd[:,i]>kd[:,j]).astype('i')-(kd[:,i]<kd[:,j]).astype('i')
    ok=(sign[1]<0)&(sign[4]<0)&(sign[3]!=0)
    cell=(sign[3]<0)*4+(pos>=1000)*2+(m[1]<-1e-4)
    for b in range(8):
        t=ok&(cell==b);z=out[:,1+b]
        z[:,0]=t.sum();z[:,1]=m[:,t].sum(1)
        z[:,2]=(sign[:,t]>0).sum(1);z[:,3]=(sign[:,t]==0).sum(1)
        z[:,4]=(sign[:,t]<0).sum(1)
        z[:,5]=(1./((pos[t]+1)*rel.sum())).sum()
        z[:,6]=(sign[:,t]>0).astype('d')@(1./((pos[t]+1)*rel.sum()))
        z[:,7]=np.sum(t & (i==idx))
    return out

def measure(raw,rel,idx):
    import torch
    u=torch.from_numpy(raw)
    pred=((u+1.)*.5).clamp(torch.finfo(u.dtype).eps,1.)
    order=pred.topk(len(rel),sorted=True).indices.numpy()
    return contrast(raw,pred.numpy(),order,rel,idx)
