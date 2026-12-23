"""Tests of per-image consideration constraints using central and source controls."""
from pathlib import Path
from hashlib import sha256
from itertools import combinations
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return sha256(f.read_bytes()).hexdigest()
assert sha(d/'choice_bound-plan.md')=='90de907ab59acd9d358c31d7a722932a619c4d60d473e0b14a349ece97dee12b'
r=np.load(d/'native_support.npz');f=np.load(d/'choice_bound.npz')
for t,c in [('code','choice_bound'),('ep','event_pair'),('nt','native_ties'),('rm','refine_measure')]:
    assert f[t]==sha(p.with_name(c+'.py'))
assert f['ref']==sha(d/'native_support.npz') and f['c']==601/32520 and f['err']<1e-10
s=r['s'];g=r['g'];y=g[s];x=f['x']
q=f['q'];a=f['g']
assert x.shape==(14179,2,10) and np.isfinite(x).all()
np.testing.assert_allclose(x[:,:,:4],np.load(d/'event_pair.npz')['x'][:,:,:4],atol=1.e-10,rtol=0)
print(f['gpu'],f['code'],sha(d/'choice_bound.npz'),'component error',f['err'])
rng=np.random.default_rng(42)
for j in range(100):
    v=rng.dirichlet(np.full(8,.4))[1:];c=rng.random()
    best=max(sum(t)-1+(1-c)**k for k in range(8) for t in combinations(v,k))
    h=np.max(np.cumsum(np.sort(v)[::-1])-1+(1-c)**np.arange(1,8))
    assert abs(max(h,0)-best)<1e-13 and best+1e-13>=np.maximum(v-c,0).sum()
print('all subsets checked in 100 small cases')
for tag,V,n in [('query',q,len(y)),('gallery',a,len(g)),('source',a[np.unique(s)],2500)]:
    assert V.shape==(n,5) and np.isfinite(V).all()
    assert (V[:,3]+1e-10>=V[:,2]).all() and (V[:,3]<=V[:,0]+1e-10).all()
    print(tag,'mass E, max E, U, H, k',np.round(V.mean(0),7))
    print('positive U and H rates',np.round((V[:,2:4]>1e-12).mean(0),7))
B=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
def stat(label,v,w,ref=0.):
    num=np.bincount(y,v*w);den=np.bincount(y,w)
    assert len(den)==25
    h=B@den
    lo,hi=np.quantile((B@num)[h>0]/h[h>0],[.025,.975])
    z=num.sum()/den.sum()
    print(label,'%+.8f [%.8f,%.8f] %d/%d'%(z,lo,hi,sum(num>ref*den),sum(den>0)))
    return z,lo,hi
for j,name in [(2,'U'),(3,'H')]:
    stat('source minus sketch '+name,a[s,j]-q[:,j],1./np.bincount(s)[s])
for k,t in enumerate(['class','source']):
    v=x[:,k];ok=v[:,1]>0;cut=np.median(v[ok,3])
    for b,sel in enumerate([ok,ok&(v[:,3]<=cut)]):
        w=sel.astype(float)
        if k:w/=np.maximum(1,np.bincount(s[sel],minlength=len(g))[s])
        print(t,b,'sketches and total weight',sel.sum(),round(w.sum(),4),'median width',round(cut,8))
        A=stat('F correct minus wrong',v[:,4],w)
        U=stat('within E',v[:,6],w)
        stat('E share',v[:,8],w)
        stat('F correct higher',v[:,5],w,.5)
        if k==b==0:print('rare choice gate',bool(A[2]<0 and U[0]<0))
