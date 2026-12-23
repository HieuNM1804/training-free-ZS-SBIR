"""Sensitivity over 25 deletions of a query class, keeping all photos fixed."""
from pathlib import Path
import hashlib,numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
assert sha(d/'role_biflip_loo-plan.md')=='60709e8cedb7572efb94c3bc9fae17dc209caf3853a3c9c01e9694316e4448a6'
f=np.load(d/'role_biflip_loo.npz');r=np.load(d/'role_biflip.npz')
assert f['code']==sha(p.with_name('role_biflip_loo.py')) and f['src']==r['code']==sha(p.with_name('role_biflip.py'))
np.testing.assert_allclose(f['ap'],r['ap'],rtol=0,atol=1e-8)
a=np.load(d/'native_support.npz');n=f['counts'];np.testing.assert_array_equal(n,np.bincount(a['g'][a['s']]))
print(f['gpu'],f['code'],sha(d/'role_biflip_loo.npz'));print('full min max, deletion ranges only')
G=np.vstack([np.ones(25),1-np.eye(25)])
def report(name,x):print(name,np.round([x[0],x[1:].min(),x[1:].max()],6))
for tag,j in [('R',2),('W0',8),('h',15)]:
 t=f[tag];assert (t>=0).all() and not t[np.triu_indices(25)].any()
 u=100*np.einsum('bi,bj,ijk->bk',G,G,t)/(G@n)[:,None]
 np.testing.assert_allclose(u[0,:2],r['values'][j:j+2],atol=2e-6,rtol=0)
 for i,key in enumerate(('gain','loss','own')):report(tag+' '+key,u[:,i])
 if tag=='R':
  z,both,opposed=u[:,3:].T;np.testing.assert_allclose(z[0],r['values'][17],atol=2e-6,rtol=0)
  rest=z-both-opposed;assert np.all(rest>=-1e-6)
  for key,result in [('z',z),('P',both),('Q',opposed),('rest',rest),('P-Q',both-opposed),('P/z percent',100*both/z)]:report(key,result)
