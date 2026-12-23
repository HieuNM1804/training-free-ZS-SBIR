from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return sha256(f.read_bytes()).hexdigest()
f=np.load(d/'role_ceiling.npz');x=f['x'];n=f['n'];assert x.shape==(25,13) and np.isfinite(x).all()
assert sha(d/'role_ceiling-plan.md')=='8a12ad62a053c95a025ec2b69dcff1d50d013644da573ab825a433fe9000da66'
assert f['code']==sha(p.with_name('role_ceiling.py')) and f['err']<1e-6
print(f['gpu'],f['code'],sha(d/'role_ceiling.npz'),f['err'])
np.testing.assert_allclose(x[:,0]+x[:,1::3].sum(1),n,rtol=0,atol=1e-9)
np.testing.assert_allclose(x[:,10],np.load(d/'role_tilt.npz')['a'][:,1],rtol=0,atol=1e-8)
assert (x[:,2::3]>=-1e-8).all() and (x[:,3::3]-x[:,2::3]>=-1e-8).all()
r=np.load(d/'native_support.npz');y=r['g'][r['s']];np.testing.assert_array_equal(n,np.bincount(y))
W=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
def stat(tag,u,b):
 t=100*(W@u)/(W@b);print(tag,round(t[0],5),np.round(np.quantile(t[1:],[.025,.975]),5))
stat('mAP',x[:,0],n)
for j,label in enumerate(['00','01','10','11']):
 a,b,c=x[:,1+3*j:4+3*j].T;print(label);stat('loss %',a,n-x[:,0]);stat('cost',a,n);stat('within runs',b,n);stat('upper',c,n)
