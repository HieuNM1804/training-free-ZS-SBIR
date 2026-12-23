"""Recompute paired contrasts with the unchanged R from role_posnull."""
from pathlib import Path
from hashlib import sha256
import numpy as np

p = Path(__file__).resolve()
d = p.parents[2] / 'docs/results/ext1-pair-replay'
def digest(f):
    return sha256(f.read_bytes()).hexdigest()

a = np.load(d/'role_headproduct.npz')
b = np.load(d/'role_posnull.npz')
assert a['code'] == digest(p.with_name('role_headproduct.py'))
assert a['sec'] == digest(p.with_name('role_secant.py'))
for k in ['ph', 'sk', 'ev', 'sec']:
    assert a[k] == b[k]
assert a['errors'].max() < 1e-9
print(a['gpu'], digest(d/'role_headproduct.npz'), a['errors'])
m = np.concatenate([b['a'][:1], a['a']])
extra = np.concatenate([b['extra'][:1], a['extra']])
assert m.shape == (3,2,25,3) and extra.shape == (3,25,2)
assert np.allclose(m[:,1],m[0,1],atol=1e-9,rtol=0)
n = np.column_stack([m[0,1], m[0,1,:,:2]])
np.testing.assert_allclose(n.sum(0), [14179,14179,2500,14179,14179])
x = np.concatenate([m[:,0], extra], 2)
assert np.isfinite(x).all() and (x >= 0).all() and (x <= n+1e-6).all()
w = np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
print('AP P100 source AP200 P200')
for k,t in zip(['R','head','random expectation'],x):
    print(k, np.round(100*t.sum(0)/n.sum(0),5))
for k,u in [('head-R',x[1]-x[0]),('head-random',x[1]-x[2]),('random-R',x[2]-x[0])]:
    z = 100*(w@u)/(w@n)
    ci = np.vstack([z[0],np.quantile(z[1:],[.025,.975],axis=0)]).T
    print(k,' '.join('%.4f [%.4f,%.4f]' % tuple(q) for q in ci), (u>0).sum(0))
