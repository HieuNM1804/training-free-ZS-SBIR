"""Reproduce stratified cosine contrasts without changing a single rank."""
from pathlib import Path
import numpy as np,hashlib
src=Path(__file__).resolve();d=src.parents[2]/'docs/results/ext1-pair-replay'
sha=lambda f:hashlib.sha256(src.with_name(f).read_bytes()).hexdigest()
p=np.load(d/'matched.npz');ref=np.load(d/'rank-diagnostic.npz');t=p['table']
assert str(p['code'])==sha('matched.py') and str(ref['code'])==sha('rank_diagnostic.py')
assert t.shape==(25,5,3,8) and np.isfinite(t).all() and p['err'].max()<1e-6
assert all(p[k]==ref[k] for k in ('q','g'))
np.testing.assert_allclose(t[:,:,0,0],ref['table'][:,:,0],atol=1e-8)
np.testing.assert_allclose(t[:,:,1,0],ref['table'][:,:,3],atol=1e-8)
np.testing.assert_allclose(t[:,:,0,1],ref['table'][:,:,2]-ref['table'][:,:,1],atol=2e-6)
b=np.random.default_rng(42).multinomial(25,np.ones(25)/25,5000)
for i,g in enumerate('ABCD*'):
    x=t[:,i] if i<4 else t.sum(1)
    for j in [1,2]:
        w,v,c,h,l,a,gt,gap=x[:,j].T
        assert w.min()>0 and np.all(w<=x[:,j-1,0]+1e-7)
        if j==2:assert np.all(gap/w<=.001000001)
        print(g,['','all','near'][j], 'coverage, raw, matched, CI95 low/high, higher, lower, any class, fraction>0, classes>0')
        print(*(round(float(z),6) for z in [w.sum()/x[:,0,0].sum(),v.sum()/w.sum(),c.sum()/w.sum(),*np.quantile((b@c)/(b@w),[.025,.975]),h.sum()/w.sum(),l.sum()/w.sum(),a.sum()/w.sum(),gt.sum()/w.sum(),(c>0).sum()]))
