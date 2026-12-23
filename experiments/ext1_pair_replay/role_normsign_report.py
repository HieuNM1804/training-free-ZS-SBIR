"""Per-class AP attribution, conditioning on class offsets before averaging."""
from pathlib import Path
import hashlib
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(a):return hashlib.sha256(a.read_bytes()).hexdigest()
assert sha(d/'role_normsign-plan.md')=='0863911b5803e82b9181cb922736284ea2bd4182b569ec88a58fca2954ec6c28'
f=np.load(d/'role_normsign.npz');r=np.load(d/'role_normfactor.npz');a=f['a']
assert f['code']==sha(p.with_name('role_normsign.py')) and all(np.array_equal(f[k],r[k]) for k in ('ck','rm','se','ref','length'))
assert a.shape==(2,8,14179) and np.isfinite(a).all()
ref=np.load(d/'native_support.npz');y=ref['g'][ref['s']];n=np.bincount(y);assert len(n)==25
s=np.stack([a[:,:,y==j].sum(-1) for j in range(25)],-1)
R=r['a'][:,0,:,0].reshape(2,4,25);err=100*abs((s[:,[0,4,3,7]]-R).sum(2))/len(y)
print(f['gpu'],sha(d/'role_normsign.npz'),'max AP diff',err.max());assert err.max()<.005
w=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
for tag,h in zip(['z','linear'],s):
 for name,V in zip(['noA','withA','average'],[h[:4],h[4:],(h[:4]+h[4:])/2]):
  x,b,c,u=V;P=(b-x+u-c)/2;N=(c-x+u-b)/2
  for k,t in [('P',P),('N',N),('N-P',N-P),('total',N+P)]:
   v=100*(w@t)/(w@n);l,g=np.quantile(v[1:],[.025,.975]);print(tag,name,k,'%.5f [%.5f,%.5f]'%(v[0],l,g),(t>0).sum())
