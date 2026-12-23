"""Recompute paired contrasts for latent addresses against the original z and a matched order control."""
from pathlib import Path
from hashlib import sha256
import numpy as np

p = Path(__file__).resolve()
d = p.parents[2] / 'docs/results/ext1-pair-replay'
def digest(f):
    return sha256(f.read_bytes()).hexdigest()

a = np.load(d/'role_latentcls.npz')
b = np.load(d/'role_metricshift.npz')
r = np.load(d/'role_bridge.npz')
assert a['code'] == digest(p.with_name('role_latentcls.py'))
assert a['sec'] == digest(p.with_name('role_secant.py'))
assert a['ck'] == r['ck']
for k in ['ev','ref','rm']:
    assert a[k] == b[k]
assert (a['errors'] < [5.e-5,5.e-5,3.e-6]).all()
print(a['gpu'], digest(d/'role_latentcls.npz'), a['errors'])
print('mean TV, JS nats and peak change, sketch then photo')
print(np.round(a['stats'],7))
m,extra = a['a'],a['extra']
assert b['tags'][-1] == 'z'
np.testing.assert_allclose(m[0,0],r['a'][0,0,1,1,0],atol=1e-6,rtol=0)
np.testing.assert_allclose(m[0,0,:,:2],b['sums'][-1,:,:2],atol=1e-5,rtol=0)
np.testing.assert_allclose(extra[0],b['sums'][-1,:,2:],atol=1e-5,rtol=0)
assert m.shape == (3,2,25,3) and extra.shape == (3,25,2)
assert np.allclose(m[:,1],m[0,1],atol=1e-9,rtol=0)
n = np.column_stack([m[0,1], m[0,1,:,:2]])
np.testing.assert_allclose(n.sum(0), [14179,14179,2500,14179,14179])
x = np.concatenate([m[:,0], extra], 2)
assert np.isfinite(x).all() and (x >= 0).all() and (x <= n+1e-6).all()
w = np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
print('AP P100 source AP200 P200')
for k,t in zip(['z','latent','order'],x):
    print(k, np.round(100*t.sum(0)/n.sum(0),5))
for k,u in [('latent-z',x[1]-x[0]),('latent-order',x[1]-x[2]),('order-z',x[2]-x[0])]:
    z = 100*(w@u)/(w@n)
    ci = np.vstack([z[0],np.quantile(z[1:],[.025,.975],axis=0)]).T
    print(k,' '.join('%.4f [%.4f,%.4f]' % tuple(q) for q in ci), (u>0).sum(0))
