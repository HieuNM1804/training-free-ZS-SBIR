"""Split the order effect across two fixed vocabulary groups, no model choice."""
from hashlib import sha256
from pathlib import Path
from itertools import permutations
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(x):return sha256(x.read_bytes()).hexdigest()
f=np.load(d/'role_vocaborder.npz');r=np.load(d/'role_spectrum.npz')
assert sha(d/'role_vocaborder-plan.md')=='1eabf065ea499fed8b1bcbe05a5630ef0afa8604d19344ab9e82f559725c6746'
for k,v in [('code','role_vocaborder'),('ang','role_angular'),('rm','refine_measure')]:assert f[k]==sha(p.with_name(v+'.py'))
for key in ['ref','ev','ck','n']:np.testing.assert_array_equal(f[key],r[key])
assert f['err']<1e-6
n=f['n'];assert n.sum()==14179 and f['sums'].shape==(8,25,4)
print(f['gpu'],sha(d/'role_vocaborder.npz'),f['err'])
A=100*r['sums'][:,:,[0,2]];B=100*f['sums'][:,:,[0,2]]
C=np.concatenate([A[:4],B,A[4:]])
w=np.random.default_rng(42).multinomial(25,[.04]*25,5000)
def show(tag,x):
    lo,hi=np.quantile((w@x)/(w@n)[:,None],[.025,.975],axis=0)
    print(tag,' '.join('%+.5f [%.5f,%.5f] %d'%t for t in zip(x.sum(0)/n.sum(),lo,hi,(x>0).sum(0))),'both',int((x>0).all(1).sum()))
parts=[]
for i in range(4):
    base,e,o,full=C[i::4]
    parts.append([.5*(o-base+full-e),.5*(e-base+full-o)])
    show('names '+str(i),parts[-1][0]);show('tokens '+str(i),parts[-1][1])
O,E=np.tensordot(np.array([2,1,1,2])/6,np.array(parts),axes=1)
R=np.zeros_like(O)
for order in permutations((4,2,1)):
    i=0
    for j in order:
        if j==4:R+=(A[i+4]-A[i])/6
        i+=j
np.testing.assert_allclose(R,O+E,atol=1e-9)
for k,t in [('order',R),('names',O),('tokens',E),('difference',O-E)]:show(k,t)
