"""Geometry for a shared angular radius at which a sketch may and a photo must read as h."""
import numpy as np
import torch
from torch.nn.functional import normalize


def photo_witness(images, text):
    native=normalize(text.double())
    distance=torch.cdist(native,native)
    scores=normalize(images.double())@native.T
    winner=scores.argmax(1)
    top=scores.gather(1,winner[:,None])
    length=distance[winner]
    is_self=torch.arange(len(native),device=winner.device)[None,:]==winner[:,None]
    duplicate=((length<1e-9)&~is_self).any(1)
    margin=(top-scores)/length.clamp_min(1e-9)
    margin.masked_fill_(is_self|(length<1e-9),torch.inf)
    value,competitor=margin.min(1)
    radius=torch.where(duplicate,0.,value).clamp(0,1).asin()
    raw=scores.masked_fill(is_self,-torch.inf).max(1).values
    simple=((top[:,0]-raw)/np.sqrt(2)).clamp(0,1).asin()
    return winner,radius,simple,competitor


def costs_for_word(logits,anchor_gram,h,rows,solve):
    dot=anchor_gram[h]
    gram=anchor_gram-dot[None,:]-dot[:,None]+dot[h]
    sq=np.maximum(gram.diagonal(),0).copy()
    length=np.sqrt(sq)
    b=logits[rows]-logits[rows,h,None]
    proposal=np.divide(np.maximum(b,0),length[None,:],out=np.zeros_like(b),where=length[None,:]>1e-9)
    against=proposal.argmax(1)
    estimates=proposal[np.arange(len(rows)),against]
    lb=np.arcsin(estimates.clip(0,1))
    exact=lb.copy()
    weight=np.divide(b[np.arange(len(rows)),against],sq[against],out=np.zeros(len(rows)),where=(estimates>0)&(sq[against]>0))
    possible=b-weight[:,None]*gram[against]
    for i in np.flatnonzero(possible.max(1)>2e-11):
        active,lam,residual=solve(b[i],gram)
        squared=float(lam@b[i,active])
        assert squared>=-1e-10 and residual.max()<1e-8 and abs(lam@residual[active])<1e-8
        exact[i]=np.arcsin(np.sqrt(np.clip(squared,0,1)))
    assert np.all(exact+1e-9>=lb)
    return exact,lb


def requested_costs(u,anchors,photo_word,radius,gap,solve,progress=None):
    logits=u@anchors.T
    gram=anchors@anchors.T
    top=logits.argmax(1)
    best=logits[np.arange(len(u)),top]
    exact=np.full(logits.shape,np.inf)
    lower=np.full(logits.shape,np.inf)
    # First compare each pair against a certified lower bound, then share identical
    # sketch/word solves. Adding a photo can request a solve, never change an existing score.
    for h in np.unique(photo_word):
        distance=np.sqrt(np.maximum(gram[top,top]+gram[h,h]-2*gram[top,h],0))
        cheapest=np.arcsin(np.divide(best-logits[:,h],distance,out=np.zeros(len(u)),where=distance>1e-9).clip(0,1))
        requested=np.zeros(len(u),dtype=bool)
        for j in np.flatnonzero(photo_word==h):
            requested |= cheapest <= max(radius[j],gap[j])+1e-10
        rows=np.flatnonzero(requested)
        for start in range(0,len(rows),384):
            block=rows[start:start+384]
            exact[block,h],lower[block,h]=costs_for_word(logits,gram,h,block,solve)
        if progress and h%100==0:
            progress(h,len(rows))
    return exact,lower
