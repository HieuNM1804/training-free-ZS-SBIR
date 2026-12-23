"""Paired query class bootstrap under fixed within-class length reassignments."""
import hashlib
from pathlib import Path
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
assert sha(d/'role_normperm-plan.md')=='612e11e64df0bcdd8a2cc1533e3c80aecf804b6c7f5d6b850d322967a1bc35d2'
f=np.load(d/'role_normperm.npz');r=np.load(d/'role_normsign.npz');a=f['a']
assert f['code']==sha(p.with_name('role_normperm.py')) and all(np.array_equal(f[k],r[k]) for k in ('ck','rm','se','ref','length'))
assert a.shape==(2,28,25) and np.isfinite(a).all()
t=np.load(d/'native_support.npz');g=t['g'];y=g[t['s']];n=np.bincount(y)
assert f['ix'].shape==(8,17100)
for seed,ix in enumerate(f['ix'],42):
 rng=np.random.default_rng(seed);idx=np.empty(len(g),int)
 for j in range(25):
  q=rng.permutation(np.flatnonzero(g==j));idx[q]=np.roll(q,1)
 assert np.array_equal(ix,idx) and np.array_equal(g[ix],g) and (ix!=np.arange(len(g))).all()
X=np.stack([r['a'][:,:,y==i].sum(-1) for i in range(25)],-1)
err=(abs(a[:,:4]-X[:,[7,4,5,6]])/n).max();assert err<1e-6
print(f['gpu'],sha(d/'role_normperm.npz'),err)
w=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
def show(tag,u):
 v=100*(w@u)/(w@n);l,h=np.quantile(v[1:],[.025,.975]);print(tag,'%.5f [%.5f,%.5f]'%(v[0],l,h),'wins',int((u>0).sum()))
for name,b in zip(('z','linear'),a):
 native=b[0];m=b[1];R=b[4:].reshape(8,3,25);r0,pr,nr=R.mean(0)
 print(name,'per seed',np.round(100*R[:,0].sum(1)/n.sum(),6))
 for tag,V in [('native',native),('flat',m),('random',r0),('native-flat',native-m),('flat-random',m-r0),('native-random',native-r0),('P',(pr-r0+native-nr)/2),('N',(nr-r0+native-pr)/2),('N-P',nr-pr)]:show(name+' '+tag,V)
