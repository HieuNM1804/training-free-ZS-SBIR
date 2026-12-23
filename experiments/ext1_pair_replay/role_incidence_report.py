"""Paired decomposition of the two fixed priors. No fitting."""
from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return sha256(f.read_bytes()).hexdigest()
f=np.load(d/'role_incidence.npz');r=np.load(d/'role_metricshift.npz')
assert sha(d/'role_incidence-plan.md')=='0529d41fe3657693de8bc7eb8412c1c95ab03702e71f3232a6eceb6c43adf4d5'
for key,name in [('code','role_incidence'),('rm','refine_measure')]:assert f[key]==sha(p.with_name(name+'.py'))
assert f['ref']==r['ref'] and f['ev']==r['ev'] and f['err']<1e-6 and f['res']<1e-5
n=f['n'];np.testing.assert_array_equal(n,r['n']);assert n.sum()==14179
v=100*f['sums'];assert v.shape==(4,25,4)
print(f['gpu'],sha(d/'role_incidence.npz'),f['err'],f['res'])
a=v[[0,-1],:,:2];b=100*r['sums'][[3,5]][:,:,[0,2]]
print('max class endpoint error',abs((a-b)/n[None,:,None]).max())
np.testing.assert_allclose(a/n[None,:,None],b/n[None,:,None],atol=.02,rtol=0)
boot=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
print('all, 200, all high resolution, 200 high resolution')
for k,t in zip(['U','N','D','z'],v):print(k,t.sum(0)/n.sum())
u,top,bot,z=v
A=.5*(top-u+z-bot);B=.5*(bot-u+z-top)
np.testing.assert_allclose(A+B,z-u,atol=1e-8)
for key,t in [('z-U',z-u),('numerator',A),('divisor',B),('interaction',z+u-top-bot),('N first',top-u),('N last',z-bot),('D first',bot-u),('D last',z-top)]:
    x=np.column_stack([t[:,0],t[:,1],t[:,1]-t[:,0]])
    lo,hi=np.quantile(boot@x/(boot@n)[:,None],[.025,.975],axis=0)
    print(key,' '.join('%.5f [%.5f,%.5f] %d'%j for j in zip(x.sum(0)/n.sum(),lo,hi,(x>0).sum(0))))
