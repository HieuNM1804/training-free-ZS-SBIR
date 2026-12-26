"""Test strict checkerboard exclusion on synthetic triplets only."""
from pathlib import Path
import numpy as np,runpy
M=runpy.run_path(str(Path(__file__).with_name('four-test.py')))
g=np.random.default_rng(42);n=0;h=np.zeros(16,dtype=np.int64)
for dim in (3,8,32,128):
 for it in range(25):
    x=g.exponential(size=(4,2000,dim));x/=np.linalg.norm(x,axis=-1,keepdims=True)
    q=x[:2];v=x[2]-x[3];a=q.mean(-1,keepdims=True);s=np.linalg.norm(q-a,axis=-1,keepdims=True);u=(q-a)/s
    B,R,D,S=[np.sum((a[i]+s[i]*u[j])*v,axis=-1)/s[i,:,0] for i,j in ((0,0),(1,0),(0,1),(1,1))]
    assert np.allclose(B+S,R+D,rtol=0,atol=1e-10)
    bits=np.stack([B,R,D,S],axis=1)>0
    h+=np.bincount(bits@[8,4,2,1],minlength=16);n+=len(bits)
assert not h[6] and not h[9] and n==200000
k=h[:15].copy();k[0]+=h[15];obs=k@M['T'].T
r,d=M['identify'](obs[None,:]);assert r[0]==h[5]+h[10] and d[0]==h[3]+h[12]
print(n,h.tolist(),r[0],d[0])
