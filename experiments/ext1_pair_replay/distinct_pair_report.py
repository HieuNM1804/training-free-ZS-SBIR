from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return sha256(f.read_bytes()).hexdigest()
assert sha(d/'distinct_pair-plan.md')=='530911787807a80cb82fbc025ec280e383f2809613d632b98dec54866671c3fd'
f=np.load(d/'distinct_pair.npz');r=np.load(d/'native_support.npz')
assert f['code']==sha(p.with_name('distinct_pair.py')) and f['ref']==sha(d/'native_support.npz')
assert f['nt']==sha(p.with_name('native_ties.py')) and f['rm']==sha(p.with_name('refine_measure.py'))
assert f['cp']==sha(p.with_name('code_pair.py')) and f['ev']==r['ev']
assert f['err']<1.e-13 and f['bounds'][0]>0 and f['bounds'][1]<=1.00001
print(f['gpu'],f['code'],sha(d/'distinct_pair.npz'),'toy error / extrema',f['err'],f['bounds'])
s=r['s'];g=r['g'];y=g[s];w=1/np.bincount(s)[s]
x=f['x'];z=np.load(d/'refine_audit.npz')['candidate']
b=np.load(d.parent/'fixed-prefix-routing/results/compare-sketchy_1.npz')
np.testing.assert_array_equal(y,b['class_id'])
assert x.shape==(len(y),7) and np.isfinite(x).all()
assert x[:,4:6].min()>=0 and x[:,4:6].sum(1).max()<=99
for col in (0,6):
    assert (x[:,col]+4e-7>=x[:,2]).all() and (x[:,col]-4e-7<=x[:,3]).all()
print('AP P100 low high exact',np.round(100*x[:,[0,1,2,3,6]].mean(0),6))
print('mean abs AP discrepancy exact',round(100*abs(x[:,6]-x[:,0]).mean(),7))
B=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
def stat(name,v,wt=np.ones(len(y))):
    if len(v)==25:t=v;n=np.ones(25)
    else:t=np.bincount(y,v*wt);n=np.bincount(y,wt)
    delta=t.sum()/n.sum()
    lo,hi=np.quantile(100*(B@t)/(B@n),[.025,.975])
    print(name,'%+.6f [%.6f, %.6f] %d/25'%(100*delta,lo,hi,sum(t>0)))
    return 100*delta,lo
for tag,ref in [('B1',r['B']),('W0',r['W']),('N',r['N'])]:stat('vs '+tag,x[:,0]-ref[:,0])
a,t=stat('vs product',x[:,0]-b['product'][:,0])
_,u=stat('vs z',x[:,0]-z[:,0])
stat('worst vs z',x[:,2]-z[:,3])
stat('P100 vs z',x[:,1]-z[:,1])
def win(x):return (x[:,4]+.5*x[:,5])/99
stat('source',win(x),w)
_,l=stat('source vs z',win(x)-win(z),w)
p0=np.load(d/'code_pair.npz')['logz'];p1=f['pair']
for col,tag in enumerate(('one','log pair','top1')):
    stat(tag,p1[:,col]);stat(tag+' change',p1[:,col]-p0[:,col])
print('category gate',bool(a>=1.5 and t>0 and u>0 and x[:,0].mean()>=.75),'source gate',bool(l>0))
print('class AP z / pair, delta AP, source delta')
for j,name in enumerate(np.load(d/'radial_loss.npz')['names']):
    k=y==j
    print(name,*np.round(100*np.array([z[k,0].mean(),x[k,0].mean(),(x[k,0]-z[k,0]).mean(),np.average((win(x)-win(z))[k],weights=w[k])]),4))
