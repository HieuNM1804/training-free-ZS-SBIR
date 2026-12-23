"""Paired fixed-order and order-averaged contrasts on all classes."""
from itertools import permutations
from hashlib import sha256
from pathlib import Path
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(x):return sha256(x.read_bytes()).hexdigest()
f=np.load(d/'role_spectrum.npz');r=np.load(d/'role_metricshift.npz')
assert sha(d/'role_spectrum-plan.md')=='29ae0041f3fd2804133189e4fafa5aa53bd6c33965ab23fbebc53f2c263632b7'
for k,v in [('code','role_spectrum'),('ang','role_angular'),('rm','refine_measure')]:assert f[k]==sha(p.with_name(v+'.py'))
assert f['ref']==r['ref'] and f['ev']==r['ev'] and f['err']<1e-6
n=f['n'];np.testing.assert_array_equal(n,r['n']);assert n.sum()==14179 and f['sums'].shape==(8,25,4)
np.testing.assert_allclose(f['sums'][-1],r['sums'][-1],atol=1e-6,rtol=0)
ref=np.load(d/'role_frontier.npz')['a'][0].sum(1)
np.testing.assert_allclose(f['sums'][[0,7],:,0]/n,ref[:,:2].T/n,atol=1e-6,rtol=0)
print(f['gpu'],sha(d/'role_spectrum.npz'),f['err'])
X=100*f['sums'][:,:,[0,2]];w=np.random.default_rng(42).multinomial(25,[.04]*25,5000)
print('R S M | mAP mAP200')
for i,a in enumerate(X):print(format(i,'03b'),a.sum(0)/n.sum())
def show(tag,x):
    lo,hi=np.quantile((w@x)/(w@n)[:,None],[.025,.975],axis=0)
    print(tag,' '.join('%+.5f [%.5f,%.5f] %d'%t for t in zip(x.sum(0)/n.sum(),lo,hi,(x>0).sum(0))))
V=np.zeros((3,25,2));tags='RSM'
for order in permutations(range(3)):
    i=0
    for j in order:
        b=4>>j;V[j]+=(X[i+b]-X[i])/6;i+=b
np.testing.assert_allclose(V.sum(0),X[7]-X[0],atol=1e-9)
show('total',V.sum(0))
for j,a in enumerate(V):
    b=4>>j;show(tags[j],a)
    for i in range(8):
        if not i&b:show('edge %d-%d'%(i+b,i),X[i+b]-X[i])
show('rank minus others',V[0]-V[1]-V[2])
