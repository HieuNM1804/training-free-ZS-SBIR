from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return sha256(f.read_bytes()).hexdigest()
assert sha(d/'event_cross-plan.md')=='6b1a3af2c9b3cbaccf830afdf90e6251d1d523ab97f44dc2f2d317d10e1146c2'
f=np.load(d/'event_cross.npz');r=np.load(d/'native_support.npz');z=np.load(d/'refine_measure.npz')
a=np.load(d/'distinct_pair.npz');e=np.load(d/'event_pair.npz')
assert f['code']==sha(p.with_name('event_cross.py')) and f['ref']==sha(d/'native_support.npz')
assert f['nt']==sha(p.with_name('native_ties.py')) and f['rm']==sha(p.with_name('refine_measure.py'))
assert f['dp']==a['code'] and f['ties']==0
x=f['x'];assert x.shape==(14179,4,6) and np.isfinite(x).all()
np.testing.assert_allclose(x[:,:,0].sum(1),1.,atol=1e-10)
m=e['x'][:,0]
np.testing.assert_allclose(x[:,1:3,0].sum(1),m[:,1]/m[:,0],atol=1e-10,rtol=0)
np.testing.assert_allclose(x[:,1,0],m[:,9]*m[:,1]/m[:,0],atol=1e-10,rtol=0)
print(f['gpu'],f['code'],sha(d/'event_cross.npz'),'ties',f['ties'])
tot=x.sum(1)
for tag,old,k in [('z',z['x'],1),('distinct',a['x'],2)]:
    v=tot[:,k]-old[:,0]
    print(tag,'mAP, mean error, MAE, max abs',np.round(100*np.array([tot[:,k].mean(),v.mean(),abs(v).mean(),abs(v).max()]),7))
    assert 100*abs(v).mean()<.01
np.testing.assert_allclose(tot[:,2],a['x'][:,6],atol=1.e-7,rtol=0)
s=r['s'];g=r['g'];y=g[s];n=np.bincount(y)
B=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000);bn=B@n
def stat(name,v):
    t=np.bincount(y,v)
    lo,hi=np.quantile(100*(B@t)/bn,[.025,.975])
    print(name,'%+.6f [%.6f, %.6f] %d/25'%(100*v.mean(),lo,hi,sum(t>0)))
    return lo>0
gap=tot[:,2]-tot[:,1]
stat('total delta AP',gap);stat('total net inversion decline',tot[:,3])
for tag,v in [('above negatives',x[:,0]),('bracket better',x[:,1]),('bracket other',x[:,2]),('below negatives',x[:,3]),('bracket total',x[:,1:3].sum(1))]:
    z=v.mean(0);print(tag,'coverage AP0 AP1 net inversion delta%, share among group with fewer/more inversions',np.round(100*np.r_[z[:4],z[4:]/z[0]],6))
    dx=v[:,2]-v[:,1]
    stat('delta AP',dx)
    print('dominant',stat('loss minus half total loss',.5*gap-dx))
