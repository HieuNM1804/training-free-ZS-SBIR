"""Paired, query-weighted class bootstrap for the Ext-1 near-pair oracle."""
from pathlib import Path
import hashlib,numpy as np
here=Path(__file__).resolve();d=here.parents[2]/'docs/results/ext1-pair-replay'
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
assert sha(d/'coverage-plan.md')=='5915fedb683317a515b48345128d4d4e9986ba1f9d4c406078fe10801af22527'
assert sha(d/'coverage.npz')=='80e23a0760b0d7fa72cd5a5c7c8e58482d230a55050547a95624a6a59db3cf6d'
r=np.load(d/'coverage.npz');x=r['x'];z=np.load(d.parent/'ext1-visual-error-audit/results/zero.npz')
assert r['code']==sha(here.with_name('coverage.py')) and r['bl']==sha(here.with_name('ref_bilinear.py'))
assert r['ref']==sha(d/'channel.npz') and r['cache']==np.load(d/'channel.npz')['cache']
y=z['class_id'];ref=np.load(d/'ref-bilinear-base.npz');assert np.array_equal(y,ref['class_id'])
assert x.shape==(14179,2,2,5) and np.isfinite(x).all() and x.min()>=0
assert np.all(x[:,:,0]>=x[:,:,1]) and np.all(x[:,:,:,0:1]+1e-12>=x[:,:,:,2:])
assert np.allclose(x[:,1,:,1],np.load(d/'channel.npz')['x'][:,1,:,0])
W=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
def boot(v):return (W@np.bincount(y,weights=v))/(W@np.bincount(y))
def show(label,x):print(label,'%.6f [%.6f, %.6f]'%(x[0],*np.quantile(x[1:],[.025,.975])))
for i,ap in enumerate((z['ap_p'][:,0],ref['published_sketch'][:,0])):
    e=np.abs(1-x[:,i,0,0]-ap);print(('fixed','moment')[i],r['gpu'],'AP max error',e.max(),'n>1e-6',sum(e>1e-6))
    for j,eps in enumerate([.001,.0001]):
        a,b,c,h,g=x[:,i,j].T;print('eps',eps,'count',int(b.sum()))
        show('base AP',100*boot(1-a));show('bracket share %',100*boot(c)/boot(a));show('near share %',100*boot(h)/boot(a));show('oracle gain pp',100*boot(g));show('oracle AP',100*boot(1-a+g))
    assert e.max()<1e-6
