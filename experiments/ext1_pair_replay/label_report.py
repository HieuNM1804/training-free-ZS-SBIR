"""Separate label information from V-specific evidence in oracle diagnostics."""
from pathlib import Path
import numpy as np,hashlib
here=Path(__file__).resolve();d=here.parents[2]/'docs/results/ext1-pair-replay'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
f=d/'label.npz'
assert sha(f)=='65c55b155b2b0f65c3d055718a0d4b077f8ae0599fcf0f2880225d592d33af30'
r=np.load(f);assert r['code']==sha(here.with_name('label.py')) and r['ref']==sha(d/'readgate.npz') and r['dependency']==sha(here.with_name('rivals.py'))
x=r['x'];geo=r['geo'];assert x.shape==(7,14179) and geo.shape==(14179,4) and np.isfinite(geo).all() and (x>=0).all() and (x<=1).all()
assert abs(x[:2]-np.load(d/'readgate.npz')['x'][[1,3],:,0]).mean(1).max()<1e-6
np.testing.assert_allclose(geo[:,1]+geo[:,2],1,rtol=0,atol=1e-10)
y=np.load(d.parent/'ext1-visual-error-audit/results/zero.npz')['class_id'];W=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
def show(name,v):
    t=(W@np.bincount(y,v))/(W@np.bincount(y));print(name,*[round(float(u),5) for u in (t[0],*np.quantile(t[1:],[.025,.975]))])
print('sha',sha(f))
for key,row in zip(['old','new','class change','old centroid','centered old centroid','in span','out of span'],x):
    print(key,round(row.mean()*100,5));show('vs final',100*(row-x[1]))
for i in (3,4):show('centroid vs change',100*(x[i]-x[2]))
for key,v in zip(['tangent','parallel energy','perpendicular energy','cos centered class'],geo.T):show(key,v)
