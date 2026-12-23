"""Replay upper bounds on full-depth AP without fitting a prior."""
from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return sha256(f.read_bytes()).hexdigest()
f=np.load(d/'role_priorbound.npz');r=np.load(d/'native_support.npz')
assert sha(d/'role_priorbound-plan.md')=='b6ca6075f5bbdcf923eac7f2fea5b3a07cadb4ae60d5a2b8f879eb18ec5d3c83'
for key,name in [('code','role_priorbound'),('rm','refine_measure')]:assert f[key]==sha(p.with_name(name+'.py'))
assert f['ref']==sha(d/'native_support.npz')
y=r['g'][r['s']];n=np.bincount(y);assert n.sum()==14179 and len(n)==25
u,z=100*f['ap'];ref=np.load(d/'role_metricshift.npz')['sums'][[3,5],:,0]*100
v=np.array([np.bincount(y,x) for x in (u,z)])
print(f['gpu'],sha(d/'role_priorbound.npz'))
print('U z max class deviation',u.mean(),z.mean(),abs((v-ref)/n).max())
np.testing.assert_allclose(v/n,ref/n,atol=.04,rtol=0)
a=100*f['ub'];parts=f['intervals'];assert list(parts)==[82,162,322,642][:len(parts)]
assert np.all(a[1:]<=a[:-1]+1e-8) and np.all(a[:,0]>=a[:,1]-1e-8)
assert np.all(a[:,:,1:]>=v.max(0)-1e-7) and np.all(a[:,:,0]>=z.mean()-1e-7)
boot=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
print('intervals range fixed upper delta query-specific upper delta and paired CI95 on relaxed gain')
for m,row in zip(parts,a):
    for name,h in zip(['full','central'],row):
        assert h[1:].sum()/len(y)>=h[0]-1e-8
        t=h[1:]-v[1];lo,hi=np.quantile((boot@t)/(boot@n),[.025,.975])
        print(m,name,'%.6f %.6f %.6f %.6f [%.6f,%.6f]'%(h[0],h[0]-z.mean(),h[1:].sum()/len(y),t.sum()/len(y),lo,hi))


def toy_cases():
    # AP is monotone in each positive if the list of all hits is used.
    from itertools import permutations,product
    rng=np.random.default_rng(42);ncase=0
    for size in (3,4,5):
        orders=np.array(list(permutations(range(size))))
        for idx in range(10):
            A,B,C,D=rng.integers(1,7,(4,size))
            # Homogeneous odds avoid evaluating infinity. Repeat a photo for ties.
            if idx%2==0:
                for arr in [A,B,C,D]:arr[0]=arr[1]
            def score(i):return (i*A+(32-i)*B)/(i*C+(32-i)*D)
            for st,en in [(0,32),(0,12),(12,32)]:
                v=np.stack([score(i) for i in range(st,en+1)])
                # Every legal ranking at these odds including all tie permutations.
                legal=(np.diff(v[:,orders],axis=2)<=0).all(2).any(0)
                for h in np.array(list(product([False,True],repeat=size)))[1:-1]:
                    def ap(z):return (np.cumsum(z,-1)*z/np.arange(1,size+1)).sum(-1)/h.sum()
                    a=np.where(h,np.maximum(v[0],v[-1])*(1+1e-9),np.minimum(v[0],v[-1])*(1-1e-9)).astype(np.float32)
                    a.view(np.int32)[:]+=h.astype(np.int32)
                    cap=ap(h[np.argsort(-a)])
                    assert cap+1e-10>=ap(h[orders[legal]]).max()
                    ncase+=1
    print(ncase,'bound checks including tied scores')

toy_cases()
