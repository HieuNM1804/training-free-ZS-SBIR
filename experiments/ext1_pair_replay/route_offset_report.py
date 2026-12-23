"""Does the same photo offset explain a majority of the net AP gain?"""
from pathlib import Path
from hashlib import sha256
import numpy as np

p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return sha256(f.read_bytes()).hexdigest()
assert sha(d/'route_offset-plan.md')=='273eb52ab45c92827bc32626b2481e59a63cde34136f02ebe20078d8c8cef8a8'
r=np.load(d/'native_support.npz');o=np.load(d/'route_mediated_ap.npz');f=np.load(d/'route_offset.npz')
for t,k in [('code','route_offset'),('os','ordered_spatial'),('rm','refine_measure')]:
    assert f[t]==sha(p.with_name(k+'.py'))
assert f['rank']==sha(d/'route_mediated_ap.npz') and f['ref']==sha(d/'native_support.npz')
print(f['gpu'],f['code'],sha(d/'route_offset.npz'))
n=np.bincount(r['g'][r['s']])
W=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
m=W@n
def stat(label,x):
    assert np.isfinite(x).all()
    lo,hi=np.quantile(x[1:],[.025,.975])
    print('%s %+.6f [%.6f, %.6f]'%(label,x[0],lo,hi))
    return lo,hi
def effect(label,v):
    print('wins',int((v>0).sum()),end=' ')
    return stat(label,100*(W@v)/m)
for v in ['v','log','z']:
    a=f[v];h=o['vboth' if v=='v' else 'zboth']
    print(v,'endpoint excess and max abs error',f[v+'err'])
    assert f[v+'err'][0]<1e-6 and a.shape==(4,25,8) and np.isfinite(a).all()
    for i,((k,j),name) in enumerate(zip([(0,1),(1,3),(0,3),(0,2)],['NN-FN','FN-FF','NN-FF','NN-NF'])):
        u,t,r0,z,D,R,C,E=a[i].T
        print(v,name,'00,10,01,11',np.round(100*np.array([u,t,r0,z]).sum(1)/n.sum(),6))
        np.testing.assert_allclose(D+R+2*C,E,rtol=1.e-9,atol=1.e-14)
        for l,x in [(k,u),(j,z)]:
            assert (h[l,:,2]<=x+1.e-6*n).all() and (h[l,:,3]>=x-1.e-6*n).all()
        b=.5*(t-u+z-r0);c=z-u-b
        l,_=effect('total',z-u)
        effect('photo shift',b);effect('remainder',c)
        lo,_=effect('shift minus remainder',b-c)
        effect('interaction',z-t-r0+u)
        stat('energy shift',(W@D)/(W@E));stat('energy remainder',(W@R)/(W@E))
        stat('energy cross',2*(W@C)/(W@E))
        print('majority of gain',l>0 and lo>0)
np.testing.assert_allclose(f['log'][:,:,[0,3]],f['z'][:,:,[0,3]],rtol=0,atol=1e-8)
print('log vs raw endpoint check passed')
