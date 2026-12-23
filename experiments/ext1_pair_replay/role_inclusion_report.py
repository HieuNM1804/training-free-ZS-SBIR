"""Reproduce the fixed photo inclusion test and compare paired effects."""
from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(path):return sha256(path.read_bytes()).hexdigest()
f=np.load(d/'role_inclusion.npz');r=np.load(d/'role_metricshift.npz')
assert sha(d/'role_inclusion-plan.md')=='8ad4594016d3dc2d19d5b5f78b536205bbc5ea3f0817d6985ef44bc441f701c4'
for key,v in [('code','role_inclusion'),('rm','refine_measure')]:assert f[key]==sha(p.with_name(v+'.py'))
for k in ['n','ev','ref']:np.testing.assert_array_equal(f[k],r[k])
assert f['err'].max()<1e-6 and f['res'].max()<1e-5
assert f['tags'].tolist()==['z','photo','reverse','entropy']
X=f['sums']*100;n=f['n'];assert X.shape==(4,25,4) and n.sum()==14179
np.testing.assert_allclose(X[0],100*r['sums'][-1],atol=1e-6,rtol=0)
print(f['gpu'],sha(d/'role_inclusion.npz'),f['err'].max(),f['res'].max())
print('mAP P100 mAP200 P200')
for tag,a in zip(f['tags'],X):print(tag,(a.sum(0)/n.sum()).round(6))
rng=np.random.default_rng(42);w=rng.multinomial(25,[.04]*25,5000)
for i,j in [(1,0),(1,2),(1,3),(2,0),(3,0)]:
    a=(X[i]-X[j])[:,[0,2]];lo,hi=np.quantile(w@a/(w@n)[:,None],[.025,.975],axis=0)
    print(f['tags'][i],'-',f['tags'][j],' '.join('%+.5f [%.5f,%.5f] %d'%t for t in zip(a.sum(0)/n.sum(),lo,hi,(a>0).sum(0))),'both',int((a>0).all(1).sum()))
for k in range(256):
    a=rng.dirichlet(np.ones(3+k%19)*.45);i=a.argmax();b=a.copy();b[i]=0
    den=1-a;den[i]=b.sum();t=b/den;h=(a+(t.sum()-t)*a+b*(a[i]/den[i]))/2
    joint=np.outer(a/den,a);np.fill_diagonal(joint,0)
    np.testing.assert_allclose(h,(joint.sum(0)+joint.sum(1))/2,atol=1e-11)
    assert np.all(np.diff(h[a.argsort()])>=-1e-12) and h.max()<.50000001 and abs(h.sum()-1)<1e-10
print('256 enumerations OK')
