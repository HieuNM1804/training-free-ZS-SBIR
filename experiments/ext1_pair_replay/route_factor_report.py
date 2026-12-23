"""Separate ranking curvature from nonadditivity at the representation and partition levels."""
from pathlib import Path
from hashlib import sha256
import numpy as np

p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return sha256(f.read_bytes()).hexdigest()
assert sha(d/'route_factor-plan.md')=='5c3a2973a96a8882e0fef40f0ea14f334aafc625b3a057efa42d179e3111b5c7'
r=np.load(d/'native_support.npz');o=np.load(d/'route_mediated_ap.npz');f=np.load(d/'route_factor.npz')
for t,k in [('code','route_factor'),('os','ordered_spatial'),('rm','refine_measure')]:
    assert f[t]==sha(p.with_name(k+'.py'))
assert f['sym']==sha(d/'route_symmetric.npz') and f['ref']==sha(d/'native_support.npz') and f['err'].max()<1e-6
print(f['gpu'],f['code'],sha(d/'route_factor.npz'),f['err'])
n=np.bincount(r['g'][r['s']])
W=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
m=W@n
def stat(label,v):
    x=100*(W@v)/m
    assert np.isfinite(x).all()
    lo,hi=np.quantile(x[1:],[.025,.975])
    print('%s %+.6f [%.6f, %.6f] %d/25'%(label,x[0],lo,hi,(v>0).sum()))
    return lo,hi
w=np.array([1,-1,-1,1])
for t in ['both','q','g']:
    raw=f[t+'0'];lin=f[t+'1'];orig=o['z'+t]
    assert raw.shape==(2,25,4) and lin.shape==(4,25,4)
    assert (orig[:,:,2].T<=raw[0]+1.e-6*n[:,None]).all() and (raw[0]<=orig[:,:,3].T+1.e-6*n[:,None]).all()
    if t=='q':
        np.testing.assert_array_equal(lin[0],lin[1]);np.testing.assert_array_equal(lin[2],lin[3])
    print(t,'AP by state, raw then pooled additive, linear then w/o marginal, w/o joint, w/o both')
    print(np.round(100*np.concatenate((raw,lin)).sum(1)/n.sum(),6))
    actual,score=raw@w
    x,u,v,z=lin@w
    cls=actual-x;marginal=.5*(x-u+v-z);joint=.5*(x-v+u-z)
    np.testing.assert_allclose(cls+marginal+joint+z,actual,rtol=0,atol=1.e-9)
    lo,_=stat('full',actual)
    stat('official minus measured',orig[:,:,0].T@w-actual)
    stat('no interaction in log scores alone',score)
    stat('no interaction in CLS alone',x)
    stat('no interaction in CLS and marginal',u)
    stat('no interaction in CLS and joint',v)
    for key,x0 in [('CLS normalization',cls),('marginal',marginal),('joint',joint),('ranking',z)]:
        stat(key,x0)
        l,_=stat(key+' minus half',x0-.5*actual)
        print('majority',lo>0 and l>0)
    stat('joint and marginal order interaction',x-u-v+z)
    stat('raw additive projection minus nested',score-z)
