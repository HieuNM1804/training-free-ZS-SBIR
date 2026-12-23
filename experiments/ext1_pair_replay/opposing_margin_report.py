"""AP-weighted cross-class conflicts for positive factors shared across all queries."""
from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return sha256(f.read_bytes()).hexdigest()
assert sha(d/'opposing_margin-plan.md')=='d7d8159dc361afec7d9b836a2b903ed33f9ba306f5fc9849a8c17e14158ff9c7'
r=np.load(d/'native_support.npz');e=np.load(d/'event_cross.npz')
f=np.load(d/'opposing_margin.npz')
for key,src in [('code','opposing_margin'),('nt','native_ties'),('rm','refine_measure')]:
    assert f[key]==sha(p.with_name(src+'.py'))
assert f['ref']==sha(d/'native_support.npz') and f['n']==512
np.testing.assert_array_equal(f['seeds'],[42,43])
g=r['g'];s=r['s'];y=g[s];x=f['x'];L=x[:,0]
assert x.shape==(14179,21) and np.isfinite(x).all()
np.testing.assert_allclose(L,1-e['x'][:,:,1].sum(1),rtol=0,atol=1.e-10)
a=x[:,1:].reshape(len(y),2,10)
assert a.min()>=0 and (a<=L[:,None,None]+1e-10).all()
for i,j in [(3,2),(4,2),(4,1),(5,2),(6,2),(7,2),(8,3),(9,4)]:
    assert (a[:,:,i]<=a[:,:,j]+1e-12).all()
tags=['q tied','r correct','exists','majority','mean','majority balanced','mean balanced','exists strict','majority strict','mean strict']
print(f['gpu'],f['code'],sha(d/'opposing_margin.npz'))
print('mean AP loss',round(100*L.mean(),7))
B=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
den=B@np.bincount(y,weights=L)
print('fraction of AP loss (%), paired interval, estimates both seeds, classes above half')
for j,key in enumerate(tags):
    vals=a[:,:,j].mean(1);total=np.bincount(y,vals)
    r0=100*a[:,:,j].sum(0)/L.sum()
    ci=np.quantile(100*(B@total)/den,[.025,.975])
    print('%-20s %8.5f [%8.5f,%8.5f] %8.5f %8.5f %d/25'%(key,100*vals.sum()/L.sum(),*ci,*r0,np.sum(total>.5*np.bincount(y,L))))
    if j==3:print('majority gate',ci[0]>50)
print('max split discrepancy pp',round(100*abs(a[:,0].sum(0)-a[:,1].sum(0)).max()/L.sum(),6))
# Check both implications by applying per-photo log biases on complete two-by-two score matrices.
rng=np.random.default_rng(42)
a=rng.normal(size=(100000,2,2))
d0=a[:,0,1]-a[:,0,0];diff=a[:,1,1]-a[:,1,0]
good=(d0>0)&(diff>0)
conflict=good&(diff<=d0);compatible=good&(diff>d0)
b=a.copy();b[conflict,:,0]+=(d0[conflict]+.2)[:,None]
b[compatible,:,0]+=((d0[compatible]+diff[compatible])/2)[:,None]
assert (b[good,0,0]>b[good,0,1]).all()
assert (b[conflict,1,0]>b[conflict,1,1]).all()
assert (b[compatible,1,0]<b[compatible,1,1]).all()
print('two-by-two strict conflicts, compatible',conflict.sum(),compatible.sum())
