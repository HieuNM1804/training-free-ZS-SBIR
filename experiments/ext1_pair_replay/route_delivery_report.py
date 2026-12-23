"""Conditional effects of the same order edits on native predictions and original AP."""
from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return sha256(f.read_bytes()).hexdigest()
assert sha(d/'route_delivery-plan.md')=='7bfbdef21f6df0c1c0972e2e82a2c8cbf5e794723120492adfd124cb73e5c1e7'
f=np.load(d/'route_delivery.npz');r=np.load(d/'native_support.npz')
a=np.load(d/'ordered_spatial.npz');b=np.load(d/'route_reversal.npz')
for t,k in [('code','route_delivery'),('nt','native_ties'),('rm','refine_measure')]:
    assert f[t]==sha(p.with_name(k+'.py'))
assert f['ref']==sha(d/'native_support.npz')
assert f['queries']==a['queries'] and f['features']==a['features'] and f['details']==b['details']
print(f['gpu'],f['code'],sha(d/'route_delivery.npz'),'replays',f['err'],f['gerr'])
g=r['g'];s=r['s'];y=g[s];n=np.bincount(y)
B=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
def stat(tag,u,v,fac=100.):
    den=B@v;ok=den>0
    assert v.sum()>0 and ok.any()
    lo,hi=np.quantile(fac*(B@u)[ok]/den[ok],[.025,.975])
    z=fac*u.sum()/v.sum()
    print(tag,'%+.6f [%.6f, %.6f] n=%d'%(z,lo,hi,round(v.sum())))
    return z,lo,hi
passed=[]
for key,tag,dn in [('stats','q',n),('gstats','g',np.bincount(g))]:
    v=f[key];assert v.shape==(2,25,13) and np.isfinite(v).all()
    for j,t in enumerate(['P','FF']):
        print(tag,t)
        z=v[j].T
        np.testing.assert_array_equal(z[0],dn)
        np.testing.assert_array_equal(z[1],b[tag][3,2,:,4])
        np.testing.assert_allclose(z[8],b[tag][3,2,:,5])
        np.testing.assert_array_equal(z[11],b[tag][3,2,:,6])
        np.testing.assert_array_equal(z[3],z[4]+z[12])
        stat('disagree',z[1],dn)
        stat('reduced gap',z[2],z[1])
        passed.append(stat('reversed',z[3],z[1])[2]<50)
        stat('b actually top',z[4],z[1])
        stat('any new top overall',z[5],dn)
        stat('mean original gap',z[6],z[1],1.)
        stat('mean new gap',z[7],z[1],1.)
        stat('Y when reversed',z[9],z[3],1.)
        stat('Y unchanged order',z[8]-z[9],z[1]-z[3],1.)
        stat('Y<0 among reversed',z[10],z[3])
print('low reversal gate',all(passed))
for tag in ['PN','PP','FF']:
    print(tag)
    w=f[tag];assert w.shape==(5,25,6) and np.isfinite(w).all()
    np.testing.assert_allclose(w[:,:,2],w[:,:,3]-w[:,:,4],atol=1.e-10,rtol=0)
    np.testing.assert_array_equal(w[:,:,0].sum(0),n)
    np.testing.assert_allclose(w[:,:,1].sum(0),a['NN'][:,0],atol=1.e-10,rtol=0)
    np.testing.assert_allclose(w[:,:,2].sum(0),a[tag][:,0]-a['NN'][:,0],atol=1.e-10,rtol=0)
    np.testing.assert_array_equal(w[3:,:,0].sum(0),f['stats'][int(tag=='FF'),:,3])
    for title,row in zip(['agree','not reduced','reduced','reversed Y>=0','reversed Y<0','opposed','total'],[*w,w[1:].sum(0),w.sum(0)]):
        c,v,delta,h,l,t=row.T
        print(title,'n',int(c.sum()),'base,delta,gain,loss in total',np.round(100*np.array([v.sum()/c.sum(),delta.sum()/len(y),h.sum()/len(y),l.sum()/len(y)]),5))
        stat('delta within',delta,c)
        if title in ('total','reversed Y<0','opposed','agree'):
            stat('weighted',delta,n)
            stat('positive part',h,n)

