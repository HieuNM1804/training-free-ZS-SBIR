"""Evaluate the fixed intercept hypothesis without computing retrieval scores."""
from pathlib import Path
import numpy as np, hashlib
here=Path(__file__).resolve();d=here.parents[2]/'docs/results/ext1-pair-replay'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(d/'ink_axis-plan.md')=='60c65c51f7a02ac6687b7c3fe3ecbcb15ccd6cb41a24c8a13a1634f0b8080de6'
r=np.load(d/'ink_axis.npz');x=r['x'];alpha=r['alpha']
assert r['code']==sha(here.with_name('ink_axis.py')) and r['cache']==np.load(d/'flat_label.npz')['cache']
assert x.shape==(3,6,14179) and np.isfinite(x).all() and (x>=0).all()
assert np.abs(x[0,:4]-x[1,:4]-x[2,:4]).max()<1e-9 and np.all(x[:,2:4]>=x[:,4:]-1e-10)
print(sha(d/'ink_axis.npz'),r['gpu'])
y=np.load(d.parent/'ext1-visual-error-audit/results/zero.npz')['class_id']
w=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
def show(k,a,b):
    z=(w@np.bincount(y,weights=a))/(w@np.bincount(y,weights=b))
    print(k,'%.6f [%.6f, %.6f]'%(a.sum()/b.sum(),*np.quantile(z,[.025,.975])))
for name,v in zip(('total','between','within'),x):
    print(name)
    for j,k in enumerate(['flat','ink','position','best ink','best position'],1):show(k,v[j],v[0])
    show('ink-flat',v[2]-v[1],v[0]);show('ink-position',v[2]-v[3],v[0])
for name,a in zip(('ink','position'),alpha):
    m=np.bincount(y,weights=a)/np.bincount(y)
    print(name,'alpha mean std range of class means',np.round([a.mean(),a.std(),m.min(),m.max()],7))
