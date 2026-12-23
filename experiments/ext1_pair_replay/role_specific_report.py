"""Check per-photo directionality at the fixed class-contrast response and all controls."""
from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return sha256(f.read_bytes()).hexdigest()
assert sha(d/'role_specific-plan.md')=='64059bb5b94c1430dba0e301adb07550e25e1bab7ccfc029b7df2d846c9891b3'
r=np.load(d/'native_support.npz');o=np.load(d/'role_peer.npz');f=np.load(d/'role_specific.npz')
for t,k in [('code','role_specific'),('nt','native_ties'),('ex','role_exchange')]:
    assert f[t]==sha(p.with_name(k+'.py'))
assert f['ref']==sha(d/'native_support.npz') and f['prior']==sha(d/'role_peer.npz') and f['axes']==sha(d/'redraw_contrast.npz')
assert f['err']<1.e-3
print(f['gpu'],f['code'],sha(d/'role_specific.npz'),'err',f['err'])
g=r['g'];n=np.bincount(g[r['s']])
W=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
def stat(label,v,w,factor=100):
    x=factor*(W@v)/(W@w)
    assert np.isfinite(x).all()
    lo,hi=np.quantile(x[1:],[.025,.975])
    print('%s %+.6f [%.6f, %.6f] %d/25'%(label,x[0],lo,hi,(v>0).sum()))
    return lo,hi
x=f['x']
assert x.shape==(2,25,4,17) and np.isfinite(x).all()
np.testing.assert_allclose(x[:,:,:,0],o['x'][:,:,:,0],rtol=0,atol=1.e-7)
passed=[]
for j,key in enumerate(['persistent','both source captions only','all fail','other']):
    a=x.mean(0)[:,j];w=a[:,0]
    print(key,'mass',w.sum()*100/n.sum())
    v=a[:,1:].reshape(25,2,4,2)
    assert v[:,:,:,0].min()>=0 and (v[:,:,:,0]<=w[:,None,None]+1.e-9).all()
    for k,reader in enumerate(['N','U']):
        for u,name in enumerate(['self','redraw','class','outside']):
            stat(reader+' '+name,v[:,k,u,0],w)
            stat(reader+' margin '+name,v[:,k,u,1],w,1)
    b=v[:,0,0,0]
    h,_=stat('N minus chance',b-w/2,w)
    l,_=stat('N minus U',b-v[:,1,0,0],w)
    r0,_=stat('N minus outside',b-v[:,0,3,0],w)
    stat('N minus same',b-v[:,0,1,0],w)
    stat('N minus class',b-v[:,0,2,0],w)
    if j<2:passed.extend([h>0,l>0,r0>0])
    for i,seed in enumerate(o['seeds']):
        z=x[i,:,j].sum(0)
        print(seed,'N and U self',np.round(100*z[[1,9]]/z[0],6))
print('criteria',list(map(bool,passed)),all(passed))
