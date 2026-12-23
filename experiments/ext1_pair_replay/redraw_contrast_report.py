"""Paired class uncertainty and independent random mapping test on true-class contrasts."""
from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return sha256(f.read_bytes()).hexdigest()
assert sha(d/'redraw_contrast-plan.md')=='962636791585d71148722b94e9080c4cb91aeb8405640d4544010415bbd42c29'
f=np.load(d/'redraw_contrast.npz')
for t,k in [('code','redraw_contrast'),('nt','native_ties'),('m','ordered_route'),('rs','redraw_span')]:
    assert f[t]==sha(p.with_name(k+'.py'))
assert f['ref']==sha(d/'native_support.npz') and f['prior']==sha(d/'redraw_span.npz')
assert f['err'].max()<1.e-6 and max(float(f['mx']),float(f['m2']))<1.e-9
print(f['gpu'],f['code'],sha(d/'redraw_contrast.npz'),f['err'],f['mx'],f['m2'])
print('features',f['features'])
r=f['x'];n=f['n']
assert r.shape==(2,25,3,3,5,25) and np.isfinite(r).all()
assert n.shape==(2,25,3,3) and n.min()>0 and (np.diff(n,axis=2)<1e-8).all()
np.testing.assert_allclose(n[:,:,0],1,rtol=0,atol=1.e-6)
np.testing.assert_allclose(r.sum(5),0,atol=1e-8,rtol=0)
W=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
rng=np.random.default_rng(43)
U=np.stack([rng.permutation(25) for _ in range(5000)])
idx=np.arange(25)
def stat(label,X):
    v=X.mean(0).diagonal()
    y=W@v/25
    lo,hi=np.quantile(y,[.025,.975])
    perm=X.mean(0)[idx,U].mean(1)
    prob=(1+np.sum(perm>=v.mean()))/5001
    halves=X.diagonal(axis1=1,axis2=2).mean(1)
    print('%s %+.6f [%.6f, %.6f] %d/25 p %.6f half %.4f %.4f'%(label,v.mean(),lo,hi,(v>0).sum(),prob,*halves))
    return lo>0
passed=[]
print('fraction of squared norm retained by projection',n.mean((0,1)))
for j,name in enumerate(['full','no CLS','no CLS or patch sum']):
    for k,kind in enumerate(['sketch','source','extra','extra A','extra B']):
        print(name,kind)
        a=r[:,:,j,:,k,:]
        pos=stat('N',a[:,:,0])
        stat('U',a[:,:,1]);stat('F',a[:,:,2])
        better=stat('N-U',a[:,:,0]-a[:,:,1])
        if j==2 and k in (1,2):passed.extend([pos,better])
print('criteria',list(map(bool,passed)),all(passed))
for k,name in enumerate(np.load(d/'radial_loss.npz')['names']):
    print(name,np.round(r[:,k,2,0,:3,k].mean(0),5))
