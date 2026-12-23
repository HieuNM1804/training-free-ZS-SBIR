from pathlib import Path
from hashlib import sha256
import numpy as np
from scipy.stats import rankdata
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return sha256(f.read_bytes()).hexdigest()
assert sha(d/'role_prior-plan.md')=='ac095f4f1d3b5410f3e716c13c13571a9b05539a32af1ef7380e06069c0bcde2'
r=np.load(d/'native_support.npz');f=np.load(d/'role_prior.npz')
assert f['code']==sha(p.with_name('role_prior.py')) and f['ref']==sha(d/'native_support.npz')
assert f['ev']==r['ev'] and f['cached']==sha(p.with_name('native_ties.py'))
g=r['g'];s=r['s'];y=g[s]
z=np.load(d.parent/'fixed-prefix-routing/results/compare-sketchy_1.npz')
np.testing.assert_array_equal(z['class_id'],y)
np.testing.assert_allclose(z['raw'][:,0],r['W'][:,0],atol=.00025,rtol=0)
boot=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
def stat(nm,v):
    t=np.bincount(y,v);n=np.bincount(y);a=100*t.sum()/n.sum()
    lo,hi=np.quantile(100*(boot@t)/(boot@n),[.025,.975])
    print(nm,'%.5f [%.5f, %.5f] %d/25'%(a,lo,hi,(t>0).sum()))
    return a,lo
def ap(a):return a[:,0].astype(float)
print(f['code'],f['gpu'],sha(d/'role_prior.npz'))
keep=f['overlap']>=0;n=keep.sum();assert n==355
for key in ('D','M'):
    v=f[key+'prior'];w=rankdata(v);x=f[key]
    assert x.shape==(14179,3) and np.isfinite(x).all()
    auc=(w[keep].mean()-(n+1)*.5)/(len(w)-n)
    print(key,'AP,P100,ties',x.mean(0,dtype=float)*100,'member AUC',round(auc,5),'quantile',np.round(np.quantile(v,[0,.25,.5,.75,1]),4))
    for k in ['B','W','N']:stat(key+' minus '+k,ap(x)-ap(r[k]))
    stat(key+' minus product',ap(x)-ap(z['product']))
gain,lo=stat('D minus M',ap(f['D'])-ap(f['M']))
a1,l1=stat('D vs raw tokenizer',ap(f['D'])-ap(r['N']))
a2,l2=stat('D vs B1 x W0',ap(f['D'])-ap(z['product']))
print('passed',bool(min(lo,l1,l2)>0 and a2>=1.5))
