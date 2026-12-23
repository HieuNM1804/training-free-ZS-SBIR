"""Matched comparisons of L2 normalization for the linear and nonlinear kernels."""
import hashlib
from pathlib import Path
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(a):return hashlib.sha256(a.read_bytes()).hexdigest()
assert sha(d/'role_euclidread-plan.md')=='1dc4f8bf2cb2c1ea32f571b60fe14605b0e5384c666b0ee4a7bac5743c8e6d6c'
f=np.load(d/'role_euclidread.npz');r=np.load(d/'role_link.npz');a=f['a']
assert f['code']==sha(p.with_name('role_euclidread.py')) and all(f[k]==r[k] for k in ('ck','rm'))
assert f['ref']==sha(d/'native_support.npz') and f['se']==r['sec']
assert a.shape==(4,2,25,3) and np.isfinite(a).all() and (f['length']>0).all()
n=a[0,1];assert np.allclose(n,a[:,1]);np.testing.assert_allclose(a[0],r['a'][1,1,1],rtol=0,atol=1e-7)
print(f['gpu'],sha(d/'role_euclidread.npz'),np.quantile(f['length'],[0,.5,1],axis=1))
w=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
print('AP P100 win99')
z,zn,l,ln=a[:,0]
for tag,x in [('z',z),('zn',zn),('l',l),('ln',ln),('zn-z',zn-z),('ln-l',ln-l),('interaction',zn-z-ln+l),('L-direct',l-r['a'][1,0,0,0])]:
 v=100*(w@x)/(w@n);parts=np.vstack([v[0],np.quantile(v[1:],[.025,.975],axis=0)]).T
 print(tag,' '.join('%.5f [%.5f,%.5f]'%tuple(t) for t in parts),(x>0).sum(0))
