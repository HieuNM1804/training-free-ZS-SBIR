"""Check a fixed-gallery contrast with unequal query and photo counts."""
import numpy as np
from offset import parts
rng=np.random.default_rng(42)
ids=np.repeat(np.arange(4),[5,4,7,9]);labels=np.repeat(np.arange(4),[2,12,9,16]);N=len(labels)
for t in range(80):
    raw=rng.normal(size=(len(ids),N))
    new=raw+rng.normal(size=(len(ids),1))+rng.normal(size=(1,N))
    known=(labels[None,:]==ids[:,None]).astype(float)
    vals=np.stack([raw,new,new+.07*known],1)
    v=np.zeros((len(ids),3,13))
    for i,c in enumerate(ids):
        a=np.where(labels==c)[0];r=a[0];y=vals[i]
        v[i,:,12]=len(a);v[i,:,5]=y[:,r];v[i,:,6]=y[:,a[1:]].mean(1);v[i,:,7]=y[:,labels!=c].mean(1)
    w,m,pi=parts(v,ids,N)
    v=pi@m
    np.testing.assert_allclose(v-v[0],[0,0,.07*(1-pi@pi)],rtol=0,atol=1e-12)
    np.testing.assert_allclose(w[:,1]-w[:,0],(m[:,1]-m[:,0])[ids],rtol=0,atol=1e-12)
print('80 offset trials OK')
