"""Signed AP decomposition after fixed candidate extraction. Not a retrieval method."""
from pathlib import Path
import hashlib
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(a):return hashlib.sha256(a.read_bytes()).hexdigest()
assert sha(d/'role_survloss-plan.md')=='aaeaa916525e0d3700cd510a143bcf391a4cc00ce07c1727a6f517dad2e97906'
f=np.load(d/'role_survloss.npz');r=np.load(d/'role_survival.npz');a=f['a']
assert f['code']==sha(p.with_name('role_survloss.py')) and f['ref']==sha(d/'role_survival.npz')
assert a.shape==(8,25,2) and np.isfinite(a).all()
n=np.stack([r['n'],np.full(25,100)],1)
err=abs((a[[0,3,4,7],:,0]-r['sums'][[0,1,3,1],:,0])/n[:,0]).max();print(f['gpu'],sha(d/'role_survloss.npz'),err);assert err<1e-5
w=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
for tag,V in [('vs_z',a[:4]),('vs_mid',a[4:])]:
 o,b,c,h=V
 for k,x in [('P',(b-o+h-c)/2),('N',(c-o+h-b)/2),('total',h-o)]:
  v=100*(w@x)/(w@n);parts=np.vstack([v[0],np.quantile(v[1:],[.025,.975],axis=0)]).T
  print(tag,k,' '.join('%.5f [%.5f,%.5f]'%tuple(t) for t in parts),(x>0).sum(0))
