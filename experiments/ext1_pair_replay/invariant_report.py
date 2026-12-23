"""Check metric projections and bootstrap the pre-specified reconstruction test."""
from pathlib import Path
import hashlib,numpy as np
here=Path(__file__).resolve();d=here.parents[2]/'docs/results/ext1-pair-replay'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(d/'invariant-plan.md')=='ce041d091cfdde89889af317185b48715b1a7e55446a62ed93ffa8bd7a377eee'
r=np.load(d/'invariant.npz');x=r['x'];u=np.load(d/'blank_path.npz')['x'][1]
assert r['cache']==np.load(d/'refshift.npz')['cache']
assert r['code']==sha(here.with_name('invariant.py')) and r['err']<1e-6
assert x.shape==(2,7,14179) and np.isfinite(x).all() and (x>=0).all()
assert np.all(x[:,6]<=x[:,1]+1e-10) and np.max(abs(x[0,0]-u[:,0]))<1e-7
print(sha(d/'invariant.npz'),r['gpu'],r['err'],'min max eigen',r['ev'][[0,-1]])
y=np.load(d.parent/'ext1-visual-error-audit/results/zero.npz')['class_id']
w=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
def show(k,a,b):
    z=(w@np.bincount(y,weights=a))/(w@np.bincount(y,weights=b))
    print(k,'%.6f [%.6f, %.6f]'%(a.sum()/b.sum(),*np.quantile(z,[.025,.975])))
for name,v in zip(('H','I'),x):
    print(name)
    for j,k in enumerate(['MSE','complement','mean_MSE','variation','energy','bound'],1):show(k,v[j],v[0])
show('b-flat',x[0,1]-u[:,1],x[0,0]);show('bound-flat',x[0,6]-u[:,1],x[0,0])
