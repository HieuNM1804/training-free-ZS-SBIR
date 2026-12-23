"""Projected energy decomposed into length, alignment and an exact signed interaction."""
from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return sha256(f.read_bytes()).hexdigest()
assert sha(d/'role_null-plan.md')=='ac090c0ecff8b43bfb6ca861e071d1c51960d2c7c36024159f72214421618dfa'
r=np.load(d/'native_support.npz');o=np.load(d/'role_crossed.npz');f=np.load(d/'role_null.npz')
for t,k in [('code','role_null'),('nt','native_ties')]:assert f[t]==sha(p.with_name(k+'.py'))
assert f['ref']==sha(d/'native_support.npz') and f['prior']==sha(d/'role_crossed.npz') and f['axes']==sha(d/'redraw_contrast.npz')
print(f['gpu'],f['code'],sha(d/'role_null.npz'),f['err'],f['cache'])
W=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
def stat(label,v,w,factor=100):
    x=factor*(W@v)/(W@w)
    assert np.isfinite(x).all()
    lo,hi=np.quantile(x[1:],[.025,.975])
    print('%s %+.6f [%.6f, %.6f] %d/25'%(label,x[0],lo,hi,(v>0).sum()))
    return lo,hi
x=f['x'];a=o['mass']
assert x.shape==(25,4,2,11,2) and np.isfinite(x).all() and f['err']<1e-8
assert x[:,:,:,:,0].min()>=0 and (x[:,:,:,:,0]<=a[:,:,None,None]+1e-8).all()
np.testing.assert_allclose(x[:,:,:,0,1],x[:,:,:,1:4,1].sum(3),atol=1.e-8,rtol=0)
for k,j in enumerate([0,1,8]):
    mx=100*abs(x[:,:,:,j,0]-o['x'][:,:,2*k:2*k+2]).sum(0)/a.sum(0)[:,None]
    print('double vs float AP-cost win absolute error',j,mx.max())
    assert mx.max()<.01
for j,key in enumerate(['persistent','both source captions only','all fail','other']):
    w=a[:,j];v=x[:,j];y=v[:,1]-v[:,0]
    print(key)
    print('wins q,j',np.round(100*v.sum(0)[:,:,0]/w.sum(),6))
    print('margins q,j',np.round(v.sum(0)[:,:,1]/w.sum(),6))
    for i,label in enumerate(['all','no CLS','square','cross','no cross','no square','length1','no CLS / L1','two','length2','two / L2']):
        stat('gap '+label,y[:,i,0],w)
        stat('margin gap '+label,y[:,i,1],w,1)
    F,H,S,Z,B,C,L,P,U,V,T=y[:,:,0].T
    stat('change by L1 normalization',P-H,w)
    stat('change by L2 normalization',T-U,w)
    square=.5*(B-H+F-C);cross=.5*(C-H+F-B)
    np.testing.assert_allclose(square+cross,F-H,atol=1.e-8,rtol=0)
    stat('added square',square,w)
    lo,_=stat('added cross',cross,w)
    l,_=stat('cross-square',cross-square,w)
    _,upper=stat('after L1 normalization',P,w)
    print('negative remains, cross dominates',upper<0,min(l,lo)>0)
