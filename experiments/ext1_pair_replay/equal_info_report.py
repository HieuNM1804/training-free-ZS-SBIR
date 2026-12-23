"""Decision on the preregistered equal-information descriptor."""
from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return sha256(f.read_bytes()).hexdigest()
assert sha(d/'equal_info-plan.md')=='d3385757a36a282d84c2ac02eefd4db578ea1a949d722c2191ad14bf40dbc7c2'
f=np.load(d/'equal_info.npz');r=np.load(d/'native_support.npz')
assert f['rm']==sha(p.with_name('refine_measure.py')) and f['nt']==sha(p.with_name('native_ties.py'))
assert f['code']==sha(p.with_name('equal_info.py')) and f['ref']==sha(d/'native_support.npz')
assert f['base']==sha(p.with_name('information_state.py')) and f['ev']==r['ev']
g=r['g'];s=r['s'];y=g[s]
B=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
print(f['gpu'],f['code'],sha(d/'equal_info.npz'))
a=np.load(d/'information_state.npz');z=np.load(d/'refine_audit.npz')['candidate']
product=np.load(d.parent/'fixed-prefix-routing/results/compare-sketchy_1.npz')
np.testing.assert_array_equal(product['class_id'],y)
assert max(f['err'])<1e-6
print('rescaling and same logit error',f['err'])
for k,n in [('q',len(y)),('g',len(g))]:
    t=f[k];assert np.isfinite(t).all() and t.shape==(n,3) and (t[:,0]>0).all()
    assert t[:,1].max()<1e-7 and t[:,2].max()<1e-5
    assert np.min((t[:,0]-1)*(601-a[k]))>-1e-4
    print(k,'min p10 median p90 max',np.round(np.percentile(t[:,0],[0,10,50,90,100]),5),'max errors',t[:,1:].max(0))
x=f['x']
assert x.shape==(len(y),6) and np.isfinite(x).all()
assert (x[:,0]+4e-7>=x[:,2]).all() and (x[:,0]-4e-7<=x[:,3]).all()
print('AP P100 low high',np.round(100*x[:,:4].mean(0),6))
def stat(name,v,w=np.ones(len(y))):
    n=np.bincount(y,w);t=np.bincount(y,v*w)
    lo,hi=np.quantile(100*(B@t)/(B@n),[.025,.975])
    print(name,'%+.6f [%.6f, %.6f] %d/25'%(100*t.sum()/n.sum(),lo,hi,sum(t>0)))
    return 100*t.sum()/n.sum(),lo
for name,V in [('B1',r['B']),('W0',r['W']),('N',r['N'])]:
    stat('vs '+name,x[:,0]-V[:,0])
avg,c=stat('vs product',x[:,0]-product['product'][:,0])
_,lo=stat('vs L2',x[:,0]-a['x'][:,0])
_,lower=stat('vs z',x[:,0]-z[:,0])
stat('vs z P100',x[:,1]-z[:,1])
stat('vs z worst tie',x[:,2]-z[:,3])
def source(t):return (t[:,4]+.5*t[:,5])/99
wt=1/np.bincount(s)[s]
stat('source',source(x),wt)
stat('source vs z',source(x)-source(z),wt)
stat('source vs L2',source(x)-source(a['x']),wt)
print('screen',bool(x[:,0].mean()>=.75 and avg>=1.5 and min(c,lo,lower)>0))
# Post hoc, give each image source equal weight in both outcomes.
da=x[:,0]-z[:,0];du=source(x)-source(z)
stat('source-balanced mAP change vs z',da,wt)
ap=np.bincount(y,da*wt);u=np.bincount(y,du*wt)
assert np.allclose(np.bincount(y,wt),100)
print('source-balanced class sign counts AP-/source+, AP+/source-, both+, both-',
      sum((ap<0)&(u>0)),sum((ap>0)&(u<0)),sum((ap>0)&(u>0)),sum((ap<0)&(u<0)))
print('source-balanced class delta AP / source')
for name,a1,u1 in zip(np.load(d/'radial_loss.npz')['names'],ap,u):
    print(name,'%+.5f %+.5f'%(a1,u1))
