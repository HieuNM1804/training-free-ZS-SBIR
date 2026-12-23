"""Swap one class on each side of the same fixed partition. Ext-1 diagnosis only."""
from pathlib import Path
import numpy as np, hashlib
here=Path(__file__).resolve()
d=here.parents[2]/'docs/results/ext1-pair-replay'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(d/'swap_class-plan.md')=='dd76cd38c7b75d0031ab3dea709aa79ac7a32ce6856fbe4a19ea5314899f9833'
assert sha(d/'half_shift.npz')=='fe6a3b9930a413d8cef80625f0b99959d26a89e567888a85c0416f48a7ff7c10'
r=np.load(d/'swap_class.npz');old=np.load(d/'half_shift.npz')
assert sha(here.with_name('swap_class.py'))==r['code'] and r['err']<1e-5
for k in ('group','weights','evaluator'):np.testing.assert_array_equal(r[k],old[k])
y=np.load(d.parent/'ext1-visual-error-audit/results/zero.npz')['class_id']
a,b=np.split(np.random.default_rng(42).permutation(25),[12]);p=r['partner']
for i,j in ((a,b),(b,a)):np.testing.assert_array_equal(p[i],np.resize(j,i.shape))
assert np.all(r['group']!=r['group'][p])
print(sha(d/'swap_class.npz'),r['gpu'],r['err'])
w=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000);n=np.bincount(y)
def show(k,v):
    h=np.bincount(y,weights=100*v);ci=np.quantile((w@h)/(w@n),[.025,.975]);om=(h.sum()-h)/(n.sum()-n)
    print(k,'%.6f [%.6f, %.6f] positive %d/25 macro %.5f omit [%.5f, %.5f]'%(100*v.mean(),*ci,(h>0).sum(),(h/n).mean(),om.min(),om.max()))
for name in ('native','fixed'):
    baseline=[];delta=[];print(name)
    for group,sign in [('same',1),('other',-1)]:
        key=name+'_'+group+'_'
        def stats(t):
            u=t[key+'S'].astype(float);v=t[key+'D'].astype(float)
            assert u.shape==v.shape==(14179,2) and np.isfinite(u+v).all()
            print(group,'S D',np.round(100*np.stack([u,v]).mean(1).ravel(),6))
            return np.array([u[:,0],v[:,0],u[:,0]-v[:,0]])
        base=stats(old);baseline.append(base);delta.append(sign*(stats(r)-base))
    full=baseline[1]-baseline[0]
    for label,row in zip(('full','same','other','resid-same','resid-other'),(full,*delta,full-delta[0],full-delta[1])):
        for k,val in zip(('S','D','interaction'),row):show(label+' '+k,val)
