"""Audit the AP difference at fixed recall positions on all Ext-1 queries."""
from hashlib import sha256
from pathlib import Path
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return sha256(f.read_bytes()).hexdigest()
f=np.load(d/'role_frontier.npz');r=np.load(d/'native_support.npz')
assert sha(d/'role_frontier-plan.md')=='41c5fb568e5fffe8b1adea3fdaa642a182e531f4e022901460b14bf5af956ad5'
for k,v in [('code','role_frontier'),('ang','role_angular'),('rm','refine_measure')]:assert f[k]==sha(p.with_name(v+'.py'))
assert f['ck']==r['ck'] and f['ref']==sha(d/'native_support.npz') and f['err']<1e-6
n=f['n'];np.testing.assert_equal(n,np.bincount(r['g'][r['s']]))
H=f['a'];assert H.shape==(2,25,4,10)
X=np.load(d/'role_bridge.npz')['a'][0]
print(f['gpu'],sha(d/'role_frontier.npz'),f['err'])
w=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
print('bin AP0 AP1 contributions net CI95 wins, positive, negative, pair delta CI95 wins, positions improved worsened %, mean FP before after')
for i,name in enumerate(['z','cos']):
    h=H[i];u=h.sum(1);print(name)
    for k in (0,1):np.testing.assert_allclose(u[:,k]/n,X[i,k,k,0,:,0]/n,atol=1e-6,rtol=0)
    np.testing.assert_allclose(u[:,9],n,atol=1e-6)
    np.testing.assert_allclose(h[:,:,1]-h[:,:,0],h[:,:,2]+h[:,:,3],atol=1e-6)
    for j,v in enumerate([u,*h.transpose(1,0,2)]):
        def ci(x,m):
            lo,hi=np.quantile(100*(w@x)/(w@m),[.025,.975])
            return '%.5f [%.5f,%.5f] %d'%(100*x.sum()/m.sum(),lo,hi,(x>0).sum())
        a=v.sum(0);print(j,np.round(100*a[:2]/n.sum(),4),ci(v[:,1]-v[:,0],n),np.round(100*a[2:4]/n.sum(),4),ci(v[:,4],v[:,9]),np.round(100*a[5:7]/a[9],3),np.round(a[7:9]/a[9],3))
