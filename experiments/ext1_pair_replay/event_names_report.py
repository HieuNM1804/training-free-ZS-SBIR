"""Compare the semantics of distinct word IDs in matched positive and negative scores."""
from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return sha256(f.read_bytes()).hexdigest()
assert sha(d/'event_names-plan.md')=='ab52088f312f1501f50a67eae6e1a53bb658ea29f347cab80f78df2e9b7eb7bb'
r=np.load(d/'native_support.npz');f=np.load(d/'event_names_precise.npz')
assert f['code']==sha(p.with_name('event_names_precise.py')) and f['ref']==sha(d/'native_support.npz')
assert f['nt']==sha(p.with_name('native_ties.py')) and f['rm']==sha(p.with_name('refine_measure.py'))
assert f['dp']==sha(p.with_name('distinct_pair.py')) and f['ties']==0 and f['err']<1.e-5
print(f['gpu'],f['code'],sha(d/'event_names_precise.npz'),'max sample error',f['err'])
c=np.load(d/'event_cross.npz')['x']
s=r['s'];g=r['g'];y=g[s];m=np.bincount(g)[y]
B=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
x=f['x'].astype(float);e=np.load(d/'event_pair.npz')['x']
assert x.shape==(len(y),2,6,15) and np.isfinite(x).all()
np.testing.assert_allclose(x[:,:,0],x[:,:,1]+x[:,:,2],atol=2e-5,rtol=1.e-5)
np.testing.assert_allclose(x[:,1,0,0],e[:,1,1],atol=1.e-7)
np.testing.assert_allclose(x[:,1,0,5],e[:,1,8],atol=1.e-6)
np.testing.assert_array_equal(x[:,1,0,14],e[:,1,9])
for k,ix in [(1,2),(2,1)]:
    print('estimated vs exact mass',k,round((x[:,0,k,0]/m).mean(),7),round(c[:,ix,0].mean(),7))
print('category D gap: estimated vs exact across queries with support',round(np.mean(x[x[:,0,0,0]>0,0,0,5]/x[x[:,0,0,0]>0,0,0,0]),6),round(e[:,0,8].mean(),6))
def stat(name,z,w):
    a=np.bincount(y,z*w,minlength=25);b=np.bincount(y,w,minlength=25)
    n=B@b;keep=n>0
    lo,hi=np.quantile((B[keep]@a)/n[keep],[.025,.975])
    print('%s %+.7f [%.7f, %.7f] %d/%d'%(name,a.sum()/b.sum(),lo,hi,sum(a>0),sum(b>0)))
    return a.sum()/b.sum(),lo,hi
res={}
for k,label in enumerate(('category','source')):
    for j,name in enumerate(('all','bad','better','bad same','bad cost','all same')):
        if k and j==4:continue
        a=x[:,k,j]
        mask=a[:,0]>0
        # For category use original per-query 1/N_pos for each position,
        # including adverse precision loss weight if indicated. Source: equal source.
        if k:w=mask/np.maximum(1,np.bincount(s[mask],minlength=len(g))[s])
        else:w=a[:,0]/m
        print(label,name,'queries',sum(mask),'weight',round(w.sum(),5))
        v=a/np.where(mask,a[:,0],1.)[:,None]
        print('positive mean distances',np.round(np.average(v[:,6:10],weights=w,axis=0),5))
        for u,t in enumerate(('tail sketch','tail photo','second sketch','second photo')):
            res[k,j,u]=stat(t,v[:,1+u],w)
        if j in (0,1):
            print('gap >0 rates',np.round(np.average(v[:,10:],axis=0,weights=w),5))
            if not k:
                for u in range(2):
                    stat('equal eligible queries '+str(u),v[:,1+u],mask.astype(float))
print('diversity gate',all(res[0,1,l][1]>0 and res[0,3,l][0]>0 for l in (0,1)))
