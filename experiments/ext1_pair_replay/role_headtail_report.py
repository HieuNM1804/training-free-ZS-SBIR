"""Rank-depth attribution and matched confidence intervals for U and z."""
from pathlib import Path
import hashlib
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
assert sha(d/'role_headtail-plan.md')=='c8b28142002777eb88f27b1a33c37734a4aadc557048c5eb972240c1531ee519'
f=np.load(d/'role_headtail.npz');r=np.load(d/'role_metricshift.npz');n=f['n'];A,B=f['U'],f['Z']
assert f['code']==sha(p.with_name('role_headtail.py')) and all(np.array_equal(f[k],r[k]) for k in ('n','ev','ref','rm'))
assert f['err']<1e-6 and n.sum()==14179 and A.shape==(25,9) and B.shape==(25,15)
print(f['gpu'],sha(d/'role_headtail.npz'),f['err'])
for X,i in [(A,3),(B,5)]:
 err=100*abs(X[:,[0,1,6]]-r['sums'][i][:,[0,2,3]])/n[:,None]
 print(r['tags'][i],100*X.sum(0)/n.sum(),'max difference',err.max());assert err.max()<.0001
 np.testing.assert_allclose(X[:,2]+X[:,3],X[:,0]);np.testing.assert_allclose(X[:,4]+X[:,5],X[:,1])
D=(B[:,:9]-A).T;H=B[:,9:].T
np.testing.assert_allclose(D[4],H[0]-H[1]+H[2],atol=1e-7)
np.testing.assert_allclose(D[6],H[3]-H[4],atol=1e-5)
w=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
tags='all at200 head tail fixed200 normalization p200 empty ties tail-head enter exit common enterP exitP replaced net'.split()
for key,x in zip(tags,[*D,D[3]-D[2],*H,H[0]-H[1]]):
 v=100*(w@x)/(w@n);l,u=np.quantile(v[1:],[.025,.975]);print(key,'%.5f [%.5f,%.5f]'%(v[0],l,u),sum(x>0))
