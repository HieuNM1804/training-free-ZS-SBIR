"""Reproduce the effect of changing the shape of the last FP matrix multiplication."""
import numpy as np
import torch as t
from direct_core import features,labels,init
from early_coverage import after

if __name__=='__main__':
    init()
    F,H,*_=features('2')
    names,L,Y,pi=labels('2')
    out={}
    for bs in (256,384):
        a=t.cat([after((F[i:i+bs]@H.T)[:,pi],L,Y[i:i+bs],len(names),1)
                 for i in range(0,len(F),bs)]).numpy()
        out[bs]=a
        first=a[np.arange(len(a)),a[:,3].astype(int)+4]
        print(bs,a[:,0].mean(),a[:,1].mean()/2,100*np.mean(first>200),first.mean(),a[:,1].mean(),np.median(first))
    diff=(out[256]!=out[384]).any(1)
    print('rows differing',np.where(diff)[0][:10].tolist(),diff.sum())
