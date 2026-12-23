from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return sha256(f.read_bytes()).hexdigest()
assert sha(d/'decision_distance-plan.md')=='eb8b03143f73a40fe52478f8aa2c28d34382ab7388702ba87a67a8a80476f97e'
f=np.load(d/'decision_distance.npz');r=np.load(d/'native_support.npz')
assert f['rm']==sha(p.with_name('refine_measure.py')) and f['nt']==sha(p.with_name('native_ties.py'))
assert f['code']==sha(p.with_name('decision_distance.py')) and f['ref']==sha(d/'native_support.npz')
g=r['g'];y=g[r['s']];B=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
print(f['gpu'],f['code'],sha(d/'decision_distance.npz'))
passed=True
for key in ('Oq','Og','Uq','Ug'):
    a=f[key];ids=f[key+'i'];gallery=key.endswith('g')
    if gallery:assert np.isin(ids,r['s']).all()
    c=(g if gallery else y)[ids];n=np.bincount(c,minlength=25)
    assert a.shape==(len(ids),2,6) and np.isfinite(a).all() and a.min()>=0 and a.max()<=1
    assert len(np.unique(ids))==len(ids)
    print(key,'different',len(ids),'of',2500 if gallery else len(y),'classes',sum(n>0))
    print('raw and geometric: source, same, other; top1 source,same,other',np.round(100*a.mean(0),5))
    def stat(name,v):
        w=B@n;ok=w>0;t=np.bincount(c,v,minlength=25)
        lo,hi=np.quantile(100*(B[ok]@t)/w[ok],[.025,.975])
        print(name,'%+.5f [%.5f, %.5f] %d/%d'%(100*v.mean(),lo,hi,sum(t>0),sum(n>0)))
        return lo
    V=a[:,1]-a[:,0]
    stat('source gain',V[:,0])
    l=stat('source minus other',V[:,0]-V[:,2])
    stat('same minus other',V[:,1]-V[:,2])
    stat('top1 source minus other',V[:,3]-V[:,5])
    if key.startswith('U'):passed=passed and l>0 and V[:,0].mean()>0
    else:passed=passed and (V[:,0]-V[:,2]).mean()>0
print('screen',bool(passed))
