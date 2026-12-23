"""Opposing intervention and whole-vocabulary tests for image-conditioned suppression."""
from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return sha256(f.read_bytes()).hexdigest()
assert sha(d/'route_symmetric-plan.md')=='371127ab114d534bcf204aaf5844478271483c55d06294535f1288123198aeb2'
r=np.load(d/'native_support.npz');a=np.load(d/'route_mediation.npz')
f=np.load(d/'route_symmetric.npz')
for t,k in [('code','route_symmetric'),('nt','native_ties'),('rm','refine_measure'),('m','ordered_route'),
            ('rt','route_transfer'),('rr','route_reversal'),('pm','route_mediation')]:
    assert f[t]==sha(p.with_name(k+'.py'))
assert f['ref']==sha(d/'native_support.npz') and f['err'].max()<1e-5 and f['cache']==a['cache']
print(f['gpu'],f['code'],sha(d/'route_symmetric.npz'),'err',f['err'])
print('states',f['qfile'],f['gfile'])
g=r['g'];s=r['s']
B=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
def stat(key,u):
    assert np.isfinite(u).all()
    lo,hi=np.quantile(u[1:],[.025,.975])
    print(key,'%+.6f [%.6f, %.6f]'%(u[0],lo,hi))
    return lo,hi
for k,y in [('q',g[s]),('g',g)]:
    counts=np.bincount(y);n=B@counts
    np.testing.assert_allclose(f[k+'f'],a[k][:,0],atol=1.e-7,rtol=0)
    for j,tag in enumerate(['union','z']):
        x=f[k+'b'][j]
        print('reverse',k,tag,'disagreements',int(x[:,0].sum()))
        t=(B@x).T
        stat('opposite patch also agrees %',100*t[1]/t[0])
        stat('old order restored by MLP among failures %',100*t[4]/(t[0]-t[3]))
        stat('full reversal %',100*t[3]/t[0])
        for u,w in [(14,'direct'),(15,'mediated'),(16,'Y')]:stat(w,t[u]/t[0])
    for j,tag in enumerate(['linear feature','linear text','normalized feature','normalized text']):
        x=f[k+'m'][j];P=f[k+'p'][j]
        assert x.shape==(25,9) and P.shape==(25,25)
        np.testing.assert_allclose(x[:,0]+x[:,1]+2*x[:,2],x[:,3],atol=1e-8,rtol=1e-12)
        D,M,C,S,rho,R,neg,small,cos=(B@x).T
        assert np.all(D>0) and np.all(M>0)
        print(k,tag)
        null=-np.einsum('kj,kj->k',B@P,B)/n/D
        stat('rho pooled',-C/D)
        stat('permuted null',null)
        u,_=stat('above null',-C/D-null)
        _,h=stat('ratio pooled',S/D)
        stat('rho mean',rho/n)
        stat('ratio mean',R/n)
        stat('negative cosine %',100*neg/n)
        stat('contracted %',100*small/n)
        stat('mean cosine',cos/n)
        print('specific and contracting',u>0,h<1)

