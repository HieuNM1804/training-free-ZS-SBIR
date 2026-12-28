"""P89 evaluator only: expected overlap, conditional on the true photo and query."""
import numpy as np

def baseline(pred,rank,gallery,label):
    good=gallery==label
    pos=pred[:2,good];r=rank[good];R=len(r)
    weights=1./(R*r.astype(float));bands=np.searchsorted([200,1000],r)
    a=np.zeros((2,R));b=np.zeros((4,R));n=0
    for c in np.unique(gallery):
        if c==label:continue
        neg=np.sort(pred[:2,gallery==c],axis=1);N=neg.shape[1];n+=N
        C,Z=[N-np.searchsorted(x,y,side='right') for x,y in zip(neg,pos)]
        a[0]+=C;a[1]+=Z
        b[0]+=C*Z/N
        b[1]+=np.maximum(0,C+Z-N)
        b[2]+=np.minimum(C,Z)
    b[3]=a[0]*a[1]/n
    return np.stack([np.bincount(bands,weights=weights*x,minlength=3) for x in b],1)
