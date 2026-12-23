"""Average over all six insertion orders, with matched positive and negative AP changes."""
import hashlib,itertools
from pathlib import Path
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
assert sha(d/'role_normgroup-plan.md')=='4839096294cbdbf0d0571e241ac682296a14154e1bf8226ade4d5d6f2168386d'
f=np.load(d/'role_normgroup.npz');r=np.load(d/'role_normsign.npz');a=f['a']
assert f['code']==sha(p.with_name('role_normgroup.py')) and all(f[k]==r[k] for k in ('rm','ref'))
assert a.shape==(32,25) and np.isfinite(a).all() and f['err']<1e-5
t=np.load(d/'native_support.npz');y=t['g'][t['s']];n=np.bincount(y)
M={tuple(key):val for key,val in zip(f['pairs'],a)}
X=np.stack([r['a'][0,:,y==i].sum(0) for i in range(25)],-1)
err=(abs(np.stack([M[0,0],M[7,7]])-X[[4,7]])/n).max();assert err<1e-6
print(f['gpu'],sha(d/'role_normgroup.npz'),err,f['err'])
B=np.zeros((3,2,25))
for order in itertools.permutations(range(3)):
 h=0
 for j in order:
  l=h|(1<<j);net=M[l,l]-M[h,h];dif=M[l,h]-M[h,l]
  B[j,0]+=(net+dif)/12;B[j,1]+=(net-dif)/12;h=l
np.testing.assert_allclose(B.sum((0,1)),M[7,7]-M[0,0],atol=1e-8)
w=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
for key,(P,N) in zip(('group','601','32520','within','group-within','total'),[*B,B[1]+B[2],B[0]-B[1]-B[2],B.sum(0)]):
 for tag,V in [('P',P),('N',N),('total',P+N)]:
  v=100*(w@V)/(w@n);l,u=np.quantile(v[1:],[.025,.975]);print(key,tag,'%.5f [%.5f,%.5f]'%(v[0],l,u),'wins',sum(V>0))
