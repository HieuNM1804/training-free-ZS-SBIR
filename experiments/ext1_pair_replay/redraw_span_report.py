"""Test whether single-sketch spatial variation is specific to other redraws of its source."""
from pathlib import Path
from hashlib import sha256
import numpy as np

p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return sha256(f.read_bytes()).hexdigest()
assert sha(d/'redraw_span-plan.md')=='258465f868d049f5adf4523f4ba59e77cda9a11c8285e2bb686aa825d4a639cb'
r=np.load(d/'native_support.npz');o=np.load(d/'ordered_spatial.npz');f=np.load(d/'redraw_span.npz')
for t,k in [('code','redraw_span'),('nt','native_ties'),('m','ordered_route')]:
    assert f[t]==sha(p.with_name(k+'.py'))
assert f['ref']==sha(d/'native_support.npz') and f['fixed']==o['fixed']
assert f['err'].max()<1e-6 and f['mx']<1e-8
print(f['gpu'],f['code'],sha(d/'redraw_span.npz'),f['err'],f['mx'])
g=r['g'];s=r['s'];n=np.bincount(s,minlength=len(g))
counts=np.stack([np.bincount(g[n>=3]),np.bincount(g[s][n[s]>=3])],1)
np.testing.assert_array_equal(f['counts'],counts)
print('counts',counts.sum(0))
W=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
def stat(label,v):
    x=(W@v)/25
    assert np.isfinite(x).all()
    lo,hi=np.quantile(x[1:],[.025,.975])
    print('%s %+.7f [%.7f, %.7f] %d/25'%(label,x[0],lo,hi,(v>0).sum()))
    return lo,hi
x=f['x'];assert x.shape==(25,3,4) and np.isfinite(x).all() and x.min()>=0 and x.max()<=512
passed=[]
for j,name in enumerate(('N','U','F')):
    print(name)
    a=x[:,j,0];stat('own',a)
    for i,tag in enumerate(['other redraw','different source','between classes'],1):
        stat(tag,x[:,j,i])
        lo,_=stat('own minus '+tag,a-x[:,j,i])
        if j==0:passed.append(lo>0)
lo,_=stat('N minus U specificity',x[:,0,0]-x[:,0,1]-x[:,1,0]+x[:,1,1])
passed.append(lo>0)
stat('N minus F specificity',x[:,0,0]-x[:,0,1]-x[:,2,0]+x[:,2,1])
print('criteria',list(map(bool,passed)),all(passed))
print('N by class')
for label,row,n in zip(np.load(d/'radial_loss.npz')['names'],x[:,0],counts):
    print(label,*n,*np.round(row,5))
