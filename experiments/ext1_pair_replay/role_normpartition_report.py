"""Partition sensitivity with the original descriptors and weights."""
from pathlib import Path
import numpy as np,hashlib
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(x):return hashlib.sha256(x.read_bytes()).hexdigest()
assert sha(d/'role_normpartition-plan.md')=='5fdaf6bec6d1f5b8644dfa84e55ce09578ca97785f8e6f9dc90464ee15286b2d'
f=np.load(d/'role_normpartition.npz');r=np.load(d/'role_normgroup.npz');a=f['a']
assert f['code']==sha(p.with_name('role_normpartition.py')) and all(f[k]==r[k] for k in ('ref','rm'))
assert a.shape==(13,8,25) and np.isfinite(a).all() and max(f['err'])<1e-5
n=np.load(d/'role_survival.npz')['n'];assert (abs(a[0]-r['a'][:8])/n).max()<1e-5
assert np.allclose(a[:,[0,7]],a[0,[0,7]],atol=1e-10,rtol=0)
print(f['gpu'],sha(d/'role_normpartition.npz'),max(f['err']))
B=(a[:,1::2]-a[:,::2]).transpose(0,2,1)@np.array([2,1,1,2])/6
W=a[:,7]-a[:,0]-B
w=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
for name,sl in [('original',slice(0,1)),('size',slice(1,7)),('mass',slice(7,13))]:
 for tag,X in [('between',B),('within',W),('within-between',W-B)]:
  t=X[sl];v=100*(w@t.mean(0))/(w@n);l,h=np.quantile(v[1:],[.025,.975]);print(name,tag,'%.5f [%.5f,%.5f]'%(v[0],l,h),np.round(100*t.sum(-1)/n.sum(),4))
