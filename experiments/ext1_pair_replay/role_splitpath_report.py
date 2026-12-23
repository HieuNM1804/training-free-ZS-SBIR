from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return sha256(f.read_bytes()).hexdigest()
f=np.load(d/'role_splitpath.npz');x=f['x'];assert x.shape==(2,4,2,25,4) and np.isfinite(x).all()
assert sha(d/'role_splitpath-plan.md')=='d8e935c64ae4b0e58b25793055743d559f6b45a5a93b8050d5eb872d5c8431b2'
for k,t in [('code','role_splitpath'),('rm','refine_measure'),('nt','native_ties')]:assert f[k]==sha(p.with_name(t+'.py'))
assert f['ref']==sha(d/'route_symmetric.npz')
print(f['gpu'],f['code'],sha(d/'role_splitpath.npz'))
np.testing.assert_allclose(x[...,:3].sum(-1),1,atol=1e-12,rtol=0)
np.testing.assert_array_equal(x[:,0,0],x[:,0,1]);np.testing.assert_allclose(x[...,0]+x[...,1]/2,x[...,3],atol=1e-12,rtol=0)
ref=np.load(d/'role_preference.npz')['x'][[0,6]]
print('NN vs float aggregate',100*(x[:,0,0].mean(1)-ref[:,:,[0,1,2,5]].mean(1)))
W=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
for j,k in enumerate('vz'):
    A,B,C,F=x[j];H=.5*(B-A+F-C);M=.5*(C-A+F-B)
    np.testing.assert_allclose(H+M,F-A,atol=1e-12,rtol=0)
    print(k,'columns shared preference,source win')
    for name,L in [('direct photo minus sketch',H[1]-H[0]),('MLP photo minus sketch',M[1]-M[0]),('photo FF-NN',F[1]-A[1]),('sketch FF-NN',F[0]-A[0])]:
        T=4*W@L[:,[1,3]];print(name,np.round(T[0],5),np.round(np.quantile(T[1:],[.025,.975],axis=0).T,5))
