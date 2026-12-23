"""Validate path substitutions and paired CIs for the relative role of MLP response."""
from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return sha256(f.read_bytes()).hexdigest()
assert sha(d/'route_mediation-plan.md')=='f2ca0d8f1d6216295a111be2cb674080935e8c0828bf954c811cbb3a8e19648c'
r=np.load(d/'native_support.npz');rev=np.load(d/'route_reversal.npz')
f=np.load(d/'route_mediation.npz');base=np.load(d/'ordered_spatial.npz');z=np.load(d/'route_delivery.npz')
for t,k in [('code','route_mediation'),('nt','native_ties'),('rm','refine_measure'),('m','ordered_route')]:
    assert f[t]==sha(p.with_name(k+'.py'))
assert f['ref']==sha(d/'native_support.npz') and f['cache']==base['features'] and f['details']==rev['details']
assert f['err'][:2].max()<1.e-5 and f['err'][2:].max()<1.e-4
print(f['gpu'],f['code'],sha(d/'route_mediation.npz'),'errors',f['err'])
print('rows',f['qfile'],f['gfile'])
B=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
def stat(label,v,n,fac=100.):
    den=B@n;valid=den>0
    assert valid.all()
    lo,hi=np.quantile(fac*(B@v)/den,[.025,.975])
    value=fac*v.sum()/n.sum()
    print(label,'%+.6f [%.6f, %.6f] n=%d'%(value,lo,hi,n.sum()))
    return lo>50
g=r['g'];s=r['s'];signs=[];mlp=[]
for key,tag in [('q','stats'),('g','gstats')]:
    X=f[key]
    assert X.shape==(2,5,25,23) and np.isfinite(X).all()
    for j,n in enumerate(['union','z']):
        V=X[j];print(key,n)
        np.testing.assert_allclose(V[0]+V[3],V[4],atol=1.e-9,rtol=0)
        np.testing.assert_allclose(V[1]+V[2],V[0],atol=1.e-9,rtol=0)
        np.testing.assert_array_equal(V[0,:,0],rev[key][j+2,2,:,4])
        np.testing.assert_allclose(V[0,:,16],rev[key][j+2,2,:,5],atol=1.e-10,rtol=0)
        np.testing.assert_allclose(V[:,:,14]+V[:,:,15],V[:,:,13]-V[:,:,10],atol=1.e-9,rtol=0)
        np.testing.assert_array_equal(V[:,:,2]-V[:,:,4]+V[:,:,5],V[:,:,3])
        if j==1:print('FF reversal count mismatches vs cached CLS',int(abs(V[0,:,3]-z[tag][1,:,3]).sum()))
        v=V[0].T;count=v[0]
        yes=stat('N already agrees',v[1],count);m=stat('MLP restored old order among failures',v[4],count-v[3])
        if j==1:signs.append(yes);mlp.append(m)
        for idx,k in [(2,'FN'),(3,'FF'),(4,'MLP blocks'),(5,'MLP facilitates'),(6,'F patch with masses'),
                      (7,'F before MLP'),(8,'N patch with masses'),(9,'N before MLP'),(19,'FF lower'),(20,'FN lower')]:
            stat(k,v[idx],count)
        for idx,k in [(10,'margin NN'),(11,'FN'),(12,'NF'),(13,'FF'),(14,'direct'),(15,'MLP'),(21,'abs direct'),(22,'abs MLP')]:
            stat(k,v[idx],count,1.)
        for idx,k in [(1,'already agrees'),(2,'new F signal')]:
            w=V[idx].T
            stat(k+' Y',w[16],w[0],1.)
            stat(k+' Y negative',w[17],w[0])
            stat(k+' FF reverses',w[3],w[0])
            stat(k+' direct',w[14],w[0],1.)
            stat(k+' MLP',w[15],w[0],1.)
print('both domains native patch majority',all(signs),'MLP restoration majority',all(mlp))
