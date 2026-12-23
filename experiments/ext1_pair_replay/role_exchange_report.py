"""Natural-source and prompt changes on identical ordered pairs, never used for inference."""
from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return sha256(f.read_bytes()).hexdigest()
assert sha(d/'role_exchange-plan.md')=='c087c10eda921b604841983a0ad9db83b241c9675b164586449b698e99a7f182'
r=np.load(d/'native_support.npz');o=np.load(d/'route_xor.npz');f=np.load(d/'role_exchange.npz')
for t,k in [('code','role_exchange'),('nt','native_ties'),('rm','refine_measure')]:
    assert f[t]==sha(p.with_name(k+'.py'))
assert f['sym']==sha(d/'route_symmetric.npz') and f['ref']==sha(d/'native_support.npz') and f['prior']==sha(d/'route_xor.npz')
print(f['gpu'],f['code'],sha(d/'role_exchange.npz'),'cupy',f['cupy'],'explicit rows',f['samples'])
g=r['g'];n=np.bincount(g[r['s']]);a=np.bincount(g)
expected=n*a*(len(g)-a)
W=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
m=W@n
def stat(label,v,den=None):
    x=100*(W@v)/(m if den is None else W@den)
    assert np.isfinite(x).all()
    lo,hi=np.quantile(x[1:],[.025,.975])
    print('%s %+.6f [%.6f, %.6f] %d/25'%(label,x[0],lo,hi,(v>0).sum()))
    return lo,hi
x=f['x']
assert x.shape==(25,3,16,5) and np.isfinite(x).all() and x.min()>=0 and f['samples']>100
np.testing.assert_array_equal(x[:,:,:,0].sum((1,2)),expected)
np.testing.assert_array_equal(x[:,2,:,0].sum(1),n*(len(g)-a))
np.testing.assert_allclose(x[:,:,:,1].sum((1,2)),n,atol=1.e-7,rtol=0)
np.testing.assert_allclose(x[:,:,:,3].sum((1,2)),o['z'][:,:,1].sum(1),rtol=0,atol=1.e-7)
np.testing.assert_allclose(x[:,:,8:,3].sum((1,2)),o['z'][:,15,1],rtol=0,atol=1.e-7)
np.testing.assert_array_equal(x[:,:,8:,2].sum((1,2)),o['z'][:,15,0])
np.testing.assert_array_equal(x[:,:,:,2].sum((1,2)),o['z'][:,1::2,0].sum(1))
assert (x[...,4]<=x[...,3]+1.e-8).all()
print('pairs',int(expected.sum()))
for name,v in [('other',x[:,:2]),('all',x)]:
    print('all orders',name)
    z=v[:,:,:,1].sum(1);N=z.sum(1)
    ok=(np.arange(16)[:,None]>>np.arange(4))&1
    D,P,S,T=(z@ok).T
    for key,u in [('qD',D),('qP',P),('sD',S),('sP',T),('image',S-D),('prompt',P-D),('image vs prompt',S-P),('interaction',D+T-P-S)]:
        stat(key,u,N)
for stable,sl in [('1111',slice(8,16)),('other',slice(0,8))]:
    print(stable)
    b=x[:,0,sl,3];c=x[:,1,sl,3];a=b+c;r0=x[:,0,sl,4]
    N=a.sum(1);D=b.sum(1)
    stat('mass',N);stat('without redraw',c.sum(1));stat('own photo',x[:,2,sl,3].sum(1))
    print('patterns qP,sD,sP costs')
    for j in range(8):
        stat(format(j,'03b')[::-1],a[:,j])
    bits=(np.arange(8)[:,None]>>np.arange(3))&1
    P,S,T=(a@bits).T
    for label,u in [('qP',P),('sD',S),('sP',T),('sD-qP',S-P),('sD & sP but not qP',a[:,6])]:
        stat(label+' %',u,N)
    l,_=stat('sD minus qP',S-P)
    h,_=stat('double rescue minus half',a[:,6]-.5*N)
    stat('redraw %',r0.sum(1),D)
    stat('redraw if double rescue %',r0[:,6],b[:,6])
    z,w=stat('redraw if double rescue minus half',r0[:,6]-.5*b[:,6])
    print('criteria image, both, redraw above, redraw below',l>0,h>0,z>0,w<0)
    stat('double rescue and redraw succeeds',r0[:,6])
    stat('double rescue and redraw fails',b[:,6]-r0[:,6])
    stat('neither image nor prompt, redraw succeeds',r0[:,0])
    stat('neither image nor prompt, redraw fails',b[:,0]-r0[:,0])
