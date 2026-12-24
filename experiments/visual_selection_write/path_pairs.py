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

MODES=('CLIP', 'FP', 'Qproj', 'P01', 'Psham', 'NP', 'Fcut', 'Ncut', 'Qcut', 'Pcut', 'Mean', 'Linear', 'Shuffle', 'Angle', 'Norm', 'Nlinear')

from numba import njit
BASES=(1,0,2)
@njit
def crossings(order,ranks,rel,idx):
    n=len(rel);m=len(order);res=np.zeros((m,n),np.int32)
    for j in range(m):
        tree=np.zeros(n+1,np.int32)
        for i in order[idx]:
            k=ranks[j,i]
            if rel[i]:
                while k>0:
                    res[j,i]+=tree[k];k&=k-1
            else:
                while k<=n:
                    tree[k]+=1;k+=k&-k
    return res

def account(raw,rel,order):
    m,n=raw.shape;R=int(rel.sum());r=np.empty_like(order)
    r[np.arange(m)[:,None],order]=np.arange(1,n+1)
    h=r[:,rel];bad=h-h.argsort(1).argsort(1)-1
    div=1./(h*R);loss=(bad*div).sum(1)
    x=raw.astype(np.float64);sd=x.std(1);std=(x-x.mean(1,keepdims=True))/np.where(sd>0,sd,1)[:,None]
    out=np.zeros((3,m,16))
    for a,k in enumerate(BASES):
        w=loss[k];pos=bad[k]*div[k];u=np.zeros(n);u[rel]=div[k]
        order0=order[k];neg=np.empty(n);neg[order0]=u[order0][::-1].cumsum()[::-1]
        neg=neg[~rel];assert abs(neg.sum()-w)<1.e-10
        z=out[a];z[:,0]=w
        for v,l in ((x,1),(std,5)):
            d=v-v[k];dp=d[:,rel];dn=d[:,~rel]
            z[:,l]=dp@pos;z[:,l+1]=dn@neg
            z[:,l+2]=w*dp.mean(1);z[:,l+3]=w*dn.mean(1)
        c=crossings(order,r,rel,k)[:,rel];good=bad[k]-c;harm=bad-c
        z[:,9]=good@div[k];z[:,10]=(harm*div).sum(1);z[:,11]=(c*(div[k]-div)).sum(1)
        z[:,12]=good.sum(1);z[:,13]=harm.sum(1);z[:,14]=loss;z[:,15]=sd
        assert np.max(np.abs(z[:,9]-z[:,10]+z[:,11]-w+loss))<1.e-10
    return out

def measure(raw,rel,idx):
    import torch
    u=torch.from_numpy(raw);pred=((u+1.)*.5).clamp(torch.finfo(u.dtype).eps,1.)
    return account(raw,rel,pred.topk(len(rel),sorted=True).indices.numpy())
