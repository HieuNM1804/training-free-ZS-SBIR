"""Check a two-by-two swap of patch response and the space projected out."""
from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return sha256(f.read_bytes()).hexdigest()
assert sha(d/'role_crossed-plan.md')=='67c4681ce74112df4db2b54f8cf0798de0ae711fe7e9d2b0cb1cb227373eab19'
r=np.load(d/'native_support.npz');o=np.load(d/'role_specific.npz');f=np.load(d/'role_crossed.npz')
for t,k in [('code','role_crossed'),('nt','native_ties')]:assert f[t]==sha(p.with_name(k+'.py'))
assert f['ref']==sha(d/'native_support.npz') and f['prior']==sha(d/'role_specific.npz') and f['axes']==sha(d/'redraw_contrast.npz')
print(f['gpu'],f['code'],sha(d/'role_crossed.npz'))
W=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
def stat(label,v,w):
    x=100*(W@v)/(W@w)
    assert np.isfinite(x).all()
    lo,hi=np.quantile(x[1:],[.025,.975])
    print('%s %+.6f [%.6f, %.6f] %d/25'%(label,x[0],lo,hi,(v>0).sum()))
    return lo,hi
x=f['x'];h=f['margin'];a=f['mass'];old=o['x'].mean(0)
assert x.shape==h.shape==(25,4,8) and np.isfinite(x).all() and np.isfinite(h).all()
np.testing.assert_allclose(a,old[:,:,0],rtol=0,atol=1.e-8)
assert x.min()>=0 and (x<=a[:,:,None]+1.e-8).all()
for t,b,j in [('win',x,[1,3]),('margin',h,[2,4])]:
    mx=abs(b[:,:,4:6]-old[:,:,j]).max()
    print('replication error class totals',t,mx)
    assert mx<.001
for j,key in enumerate(['persistent','both source captions only','all fail','other']):
    u,v,q,r,qq,jj,qj,jq=x[:,j].T;w=a[:,j]
    print(key)
    print('raw q,j; no CLS q,j; qq,jj,qj,jq',np.round(100*x[:,j].sum(0)/w.sum(),6))
    print('margins',np.round(h[:,j].sum(0)/w.sum(),6))
    l,_=stat('raw gap',v-u,w)
    stat('no CLS gap',r-q,w)
    stat('projected gap',jj-qq,w)
    stat('change by removing CLS',(r-q)-(v-u),w)
    stat('change by removing patch sum',(jj-qq)-(r-q),w)
    b,_=stat('raw minus half projected',(v-u)-.5*(jj-qq),w)
    R=.5*(jq-qq+jj-qj)
    P=.5*(qj-qq+jj-jq)
    np.testing.assert_allclose(R+P,jj-qq,atol=1.e-8,rtol=0)
    stat('patch effect',R,w);stat('plane effect',P,w)
    c,_=stat('patch minus plane',R-P,w)
    stat('interaction',qq+jj-qj-jq,w)
    print('criteria initial gap, patch exceeds plane',min(l,b)>0,c>0)
