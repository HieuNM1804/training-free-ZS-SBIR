"""Split class mean and residual effects of the log norm, diagnosis only."""
from pathlib import Path
import hashlib
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(a):return hashlib.sha256(a.read_bytes()).hexdigest()
assert sha(d/'role_normfactor-plan.md')=='104ae9bc86a89288ba30a13e088170e59aebed895b0e55349d28689accff7ef9'
f=np.load(d/'role_normfactor.npz');r=np.load(d/'role_euclidread.npz');a=f['a']
assert f['code']==sha(p.with_name('role_normfactor.py')) and all(np.array_equal(f[k],r[k]) for k in ('ck','rm','se','ref','length'))
assert a.shape==(8,2,25,3) and np.isfinite(a).all()
n=a[0,1];assert np.allclose(n,a[:,1])
print(f['gpu'],sha(d/'role_normfactor.npz'))
print('max endpoint errors',100*abs((a[[3,0,7,4],0]-r['a'][:,0]).sum(1)/n.sum(0)).max(0))
w=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
print('AP P100 win99')
for name,x in [('z',a[:4,0]),('linear',a[4:,0]),('z-linear',a[:4,0]-a[4:,0])]:
 o,m,u,b=x
 for tag,y in [('full',b),('norm',o),('A',(m-o+b-u)/2),('D',(u-o+b-m)/2),('A-D',m-u),('interaction',b+o-m-u)]:
  v=100*(w@y)/(w@n);parts=np.vstack([v[0],np.quantile(v[1:],[.025,.975],axis=0)]).T
  print(name,tag,' '.join('%.4f [%.4f,%.4f]'%tuple(t) for t in parts),(y>0).sum(0))
