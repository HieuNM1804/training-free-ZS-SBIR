import numpy as np,sys,hashlib
from pathlib import Path as P
k=int(sys.argv[1]);root=P.cwd().parent;sha=lambda p:hashlib.sha256(P(p).read_bytes()).hexdigest()
def read(i):
 f=root/str(i);r=np.load(f/'p887.npz');a=f/'exposure887.npy';assert sha(a)==str(r['cache']);return np.load(a)[i::2],r['ids'],sha(a)
v,ids,src=read(k);w,idx,ref=read(1-k);owner=np.arange(1328)//16;classes=np.arange(k,83,2);train=np.arange(1-k,83,2);assert np.array_equal(np.unique(ids//16),classes) and not np.intersect1d(ids,idx).size
# Mean AP loss from other classes. Each donor class has the same weight.
e=w[:,0].sum(0)/(train[:,None]!=owner[None]).sum(0);x=e.reshape(3,83,16);u=x[:,:,:,None];b=x[:,:,None,:];less=(u>b).sum(3);eq=(u==b).sum(3);pct=(less+.5*eq)/16;hi=1-np.clip((8-less)/eq,0,1);assert np.allclose(hi.sum(-1),8) and np.allclose(pct.mean(-1),.5)
W=hi[0].flatten();q=pct[0].flatten();terms=np.stack([v[:,:2].sum(-1),v[:,:2]@W,v[:,:2]@q],axis=-1);good=v[:,2]@W
# independent totals under the original rank data
assert np.allclose(good+(v[:,2]@(1-W)),1-terms[:,0,:,0]);assert np.all(v[:,2]>=-1e-10)
np.savez_compressed('p888.npz',ids=ids,terms=terms,good=good,ref=ref,src=src,pct=pct,hi=hi,exp=e,code=sha(__file__));print('done')
