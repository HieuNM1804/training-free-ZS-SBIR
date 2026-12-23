"""Class-bootstrap of the score numerator and competing normalizer. Analysis only."""
from pathlib import Path
import numpy as np
from hashlib import sha256
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return sha256(f.read_bytes()).hexdigest()
assert sha(d/'support_split-plan.md')=='4a2783cab01622571716723a49c27af2225ae411130db70affd4252464ec8c81'
r=np.load(d/'native_support.npz');f=np.load(d/'support_split.npz');limit=np.load(d/'native_ties.npz')
assert f['ref']==sha(d/'native_support.npz') and f['ev']==r['ev'] and f['rp']==sha(p.with_name('role_prior.py'))
assert f['code']==sha(p.with_name('support_split.py'))
x=f['x'];assert x.shape==(14179,5) and np.isfinite(x).all()
g=r['g'];s=r['s'];y=g[s]
print(f['gpu'],f['code'],sha(d/'support_split.npz'))
print('union AP/P100',100*f['union'].mean(0,dtype=float),'ties',100*f['bounds'].mean(0))
for tag,k in [('W',0),('N',4),('union',3)]:
    b=f['bounds'] if tag=='union' else limit[tag]
    a=f['union'][:,0] if tag=='union' else r[tag][:,0]
    e=np.maximum(0,np.maximum(b[:,0]-x[:,k],x[:,k]-b[:,1]))
    print(tag,'AP deviations max,mean and mean abs',100*np.abs(x[:,k]-a).max(),100*(x[:,k]-a).mean(),100*np.abs(x[:,k]-a).mean(),'outside ties, max excess',sum(e>4e-7),100*e.max())
    assert 100*e.mean()<.01
m=(np.bincount(r['Wqt']+601*y,minlength=25*601).reshape(25,601).argmax(1)!=np.bincount(r['Wgt']+601*g,minlength=25*601).reshape(25,601).argmax(1))[y]
assert m.sum()==4498
boot=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
num=.5*(x[:,1]-x[:,0]+x[:,3]-x[:,2]);den=x[:,3]-x[:,0]-num;drop=x[:,4]-x[:,3]
np.testing.assert_allclose(num+den+drop,x[:,4]-x[:,0],atol=1e-14)
def stat(n,v,sel):
    t=np.bincount(y[sel],v[sel],minlength=25);w=np.bincount(y[sel],minlength=25)
    u=boot@w;z=u>0;lo,hi=np.quantile(100*(boot[z]@t)/u[z],[.025,.975])
    print(n,'%.5f [%.5f, %.5f] %d/%d'%(100*t.sum()/w.sum(),lo,hi,(t>0).sum(),(w>0).sum()))
for k,sel in [('all',y>=0),('matched',~m),('mismatched',m)]:
    print(k,sel.sum(),100*x[sel].mean(0))
    for nm,a in [('numerator',num),('denominator',den),('N-union',drop),('num-den',num-den),('union-W official',f['union'][:,0].astype(float)-r['W'][:,0])]:
        stat(nm,a,sel)
