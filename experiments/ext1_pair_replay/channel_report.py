"""Replay the Ext-1 channel factorial, with paired bootstrap over 25 classes."""
from pathlib import Path
import hashlib,numpy as np
here=Path(__file__).resolve();d=here.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
assert sha(d/'channel-plan.md')=='75025631e8f6406849aa5ad32e4ae8aa740cee1f755c274a2de10a4bdf303818'
assert sha(d/'channel-curvature.md')=='75d62c4fe3e1ba119ee6a22086112dde3ee43d431bad605dc328e0dca930b103'
r=np.load(d/'channel.npz');x=r['x'];p=r['pair']
assert r['code']==sha(here.with_name('channel.py')) and r['bl']==sha(here.with_name('ref_bilinear.py'))
assert r['ref']==sha(d/'spatial.npz') and r['cache']==np.load(d/'spatial.npz')['cache'][0]
assert r['err']<1e-6 and x.shape==(14179,2,2,14) and p.shape==(25,4)
assert (np.isfinite(x)).all() and (x[:,:,1,0]<=x[:,:,0,0]).all()
z=np.load(d.parent/'ext1-visual-error-audit/results/zero.npz');y=z['class_id']
possible=(np.bincount(z['photo_class'])[y]-1).sum()
W=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
def show(t):
    print(' '.join('%.4f[%.4f,%.4f]'%(q[0],*np.quantile(q[1:],[.025,.975])) for q in t.T))
def summary(t):
    show(t);show(t[:,:3]-t[:,3:])
print(r['gpu'],float(r['err']),'eligible',possible,'00 01 10 11 then differences vs 11')
print('source');summary(4*W@p)
for axis,metric in enumerate(['root','moment']):
 for j,eps in enumerate([.001,.0001]):
    a=x[:,axis,j];ok=a[:,0]>0;n=a[ok,0:1];u=y[ok];b=np.bincount(u)
    assert len(b)==25 and b.min()>0
    if axis:assert (a[:,12]==.5*a[:,0]).all()
    print(metric,eps,ok.sum(),int(n.sum()),round(100*n.sum()/possible,3),'left negative',int(a[:,13].sum()))
    for name,k in [('interpolated',5),('endpoints',9)]:
        vals=a[ok,k:k+4]/n;assert vals.min()>=0 and vals.max()<=1
        t=100*(W@np.stack([np.bincount(u,weights=v) for v in vals.T],1))/(W@b)[:,None]
        print(name);summary(t)
