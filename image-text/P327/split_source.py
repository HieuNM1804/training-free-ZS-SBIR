import numpy as np
def sides(src,y):
 rng=np.random.default_rng(42);out=np.zeros(len(y),dtype='u1')
 for c in np.unique(y):
  m=y==c;s=np.unique(src[m]);assert len(s)==100 and s.min()>=0
  out[m]=np.isin(src[m],rng.permutation(s)[:50]);assert all(len(np.unique(src[m&(out==a)]))==50 for a in [0,1])
 assert not np.intersect1d(src[out==0],src[out==1]).size
 return out
