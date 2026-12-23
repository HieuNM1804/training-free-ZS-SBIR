from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return sha256(f.read_bytes()).hexdigest()
f=np.load(d/'role_sides.npz');x=f['x'];assert x.shape==(25,2,2,2,16) and np.isfinite(x).all()
assert sha(d/'role_sides-plan.md')=='f802f148733f3a4f0ab7ac591d4ef14d2e06128936cba3f5fbbb60722a367c0a'
for t,k in [('code','role_sides'),('win','role_winner_v2')]:assert f[t]==sha(p.with_name(k+'.py'))
print(f['gpu'],f['code'],sha(d/'role_sides.npz'))
np.testing.assert_allclose(x[...,0],x[...,1:6].sum(-1),atol=1e-4,rtol=1e-6)
np.testing.assert_allclose(f['loss'],np.load(d/'role_winner_v2.npz')['a'][:,0],atol=1e-8,rtol=0)
print('coverage',x[:,0,0,0,0].sum()/f['loss'].sum(),'q',x[:,1,0,0,0].sum())
W=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
def stat(tag,u):print(tag,round(u[0],5),np.round(np.quantile(u[1:],[.025,.975]),5))
for j,t in enumerate(['loss','uniform']):
 for k,h in enumerate(['near','all']):
    a,b=x[:,j,k].transpose(1,0,2);print(t,h)
    for v,name in zip((a,b),('incorrect','correct')):
        z=W@v;print(name, np.round(100*z[0,1:7]/z[0,0],4),np.round(100*z[0,7:13]/z[0,4],4),np.round(z[0,13:]/z[0,4],4))
        r=7 if name=='incorrect' else 9
        stat(name+' photo minus query',100*(z[:,r]-z[:,r+1])/z[:,4])
    for i in (3,4,6):stat('delta '+str(i),100*(W@(a[:,i]-b[:,i]))/(W@a[:,0]))
