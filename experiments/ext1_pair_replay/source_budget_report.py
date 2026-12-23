"""Tight AP limit for one arbitrary positive change at fixed negative and other positive order."""
from pathlib import Path
from hashlib import sha256
import itertools
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return sha256(f.read_bytes()).hexdigest()
assert sha(d/'source_budget-plan.md')=='dfa6ec26e7c630d757325338b2d718cfd16f7d6d11489d045e5b5832671f8a04'
r=np.load(d/'native_support.npz');z=np.load(d/'refine_measure.npz')
f=np.load(d/'source_budget.npz')
for key,src in [('code','source_budget'),('nt','native_ties'),('rm','refine_measure')]:
    assert f[key]==sha(p.with_name(src+'.py'))
assert f['ref']==sha(d/'native_support.npz') and f['ev']==r['ev']
g=r['g'];s=r['s'];y=g[s];M=np.bincount(g);m=M[y];N=len(g)
x=f['x'];assert x.shape==(14179,12) and np.isfinite(x).all()
np.testing.assert_array_equal(x[:,0],z['x'][:,0])
assert abs(x[:,1]-x[:,0]).max()<3e-7
assert x[:,2:6].min()>-1e-12 and (x[:,5,None]>=x[:,[2,4]]-1e-12).all()
def envelope(n,t):
    assert n>=2*t
    # For any ranking it suffices to move the last positive. Each displaced positive
    # i at rank u maximizes (u-i)/(u*(u+1)) at u=2*i or 2*i+1.
    return (1-t/n+np.sum(1/(4*np.arange(1,t)+2)))/t
cases=0
for n in range(2,12):
    for t in range(1,n//2+1):
        idx=np.arange(1,t+1)
        def ap(u):return (idx/np.array(u)).mean()
        peak=0
        for u in itertools.combinations(range(1,n+1),t):
            gain=[ap([1]+[j+(j<a) for j in u if j!=a])-ap(u) for a in u]
            assert max(gain)-gain[-1]<1e-12
            peak=max(peak,max(gain));cases+=1
        assert abs(peak-envelope(n,t))<1e-12
limit=np.array([envelope(N,int(t)) for t in M])[y]
assert (x[:,5]<=limit+1e-12).all()
print(f['gpu'],f['code'],sha(d/'source_budget.npz'))
print(cases,'rank lists, bounds and maxima checked')
print('N, m min max, evaluator error',N,m.min(),m.max(),abs(x[:,1]-x[:,0]).max())
print('base mAP',round(100*x[:,0].mean(),7))
print('tight per-class one-positive bounds min max',np.round(100*np.array([limit.min(),limit.max()]),6))
print('full-population bound',round(100*limit.mean(),6))
B=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
def stat(key,a):
    lo,hi=np.quantile(100*(B@np.bincount(y,a))/(B@np.bincount(y)),[.025,.975])
    print('%s %.7f [%.7f, %.7f]'%(key,100*a.mean(),lo,hi))
for j,name in enumerate(['source','first negative','expected positive','best positive'],2):stat(name,x[:,j])
stat('expected positive minus source',x[:,4]-x[:,2])
print('zero source gain percent',round(100*(abs(x[:,2])<1.e-12).mean(),6))
for j,side in [(6,'pos'),(9,'neg')]:
    t=int(x[0,j]);assert (x[:,j]==t).all() and x[:,j+1].mean()<.015<=x[:,j+2].mean()
    assert (x[:,j+2]+1e-12>=x[:,j+1]).all()
    for k in (1,2):stat(side+' '+str(t-2+k),x[:,j+k])
