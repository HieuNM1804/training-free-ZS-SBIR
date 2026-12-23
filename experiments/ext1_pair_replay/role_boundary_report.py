"""Conditional diagnostic of tangent information on both sides of a positive."""
from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return sha256(f.read_bytes()).hexdigest()
assert sha(d/'role_boundary-plan.md')=='3a57189f83ee1582be06a56a7bdb8118920b18966ba43790b03ec63c3b0298c7'
f=np.load(d/'role_boundary.npz');r=np.load(d/'native_support.npz')
for t,key in [('code','role_boundary'),('rm','refine_measure'),('nt','native_ties')]:assert f[t]==sha(p.with_name(key+'.py'))
assert f['axes']==sha(d/'redraw_contrast.npz')
print(f['gpu'],f['code'],sha(d/'role_boundary.npz'))
X=f['x'];n=f['n'];assert X.shape==(25,2,19) and np.isfinite(X).all()
np.testing.assert_array_equal(n,np.bincount(r['g'][r['s']]))
W=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
for k,key in enumerate(['cos','z']):
    V=X[:,k];a,b,c,e,h,m,loss=V[:,:7].T
    assert (c<=b).all() and (b<=a).all() and (h<=e+1e-6).all()
    np.testing.assert_array_equal(a,np.bincount(r['g'])*n)
    print(key,'mAP',100*(1-loss.sum()/n.sum()),'n',m.sum(),'total,bracket,strict',a.sum(),b.sum(),c.sum(),'positive coverage',c.sum()/a.sum(),'loss coverage',h.sum()/e.sum())
    w,v,t=V[:,7:].reshape(25,3,4).transpose(1,0,2)
    assert np.abs(V[:,[7+k,11+k,15+k]]).max()==0
    def stat(label,u):
        z=100*(W@u)/(W@m)
        assert np.isfinite(z).all()
        lo,hi=np.quantile(z[1:],[.025,.975])
        print('%s %+.5f [%.5f, %.5f] %d/25'%(label,z[0],lo,hi,(u>0).sum()))
    for j,tag in enumerate(['cos','z','N','U']):
        if j==k:continue
        print(tag,'win,harm',np.round(100*np.array([w[:,j].sum(),v[:,j].sum()])/m.sum(),5))
        stat(tag+' net',(w-v)[:,j]);stat(tag+' interp',t[:,j])
    stat('N-U net',(w-v)[:,2]-(w-v)[:,3]);stat('N-U interp',t[:,2]-t[:,3])
