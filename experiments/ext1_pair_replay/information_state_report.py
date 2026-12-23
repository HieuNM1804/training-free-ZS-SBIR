"""Ordered lexical support confidence paired with measured Renyi information."""
from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return sha256(f.read_bytes()).hexdigest()
assert sha(d/'information_state-plan.md')=='ef383dc8ad2a9f2cb55e7945b0172e18f3fba85f8b2a3659196c6c0ff0918383'
f=np.load(d/'information_state.npz');r=np.load(d/'native_support.npz')
assert f['rm']==sha(p.with_name('refine_measure.py')) and f['nt']==sha(p.with_name('native_ties.py'))
assert f['code']==sha(p.with_name('information_state.py')) and f['ref']==sha(d/'native_support.npz')
assert f['ev']==r['ev']
g=r['g'];s=r['s'];y=g[s];B=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
print(f['gpu'],f['code'],sha(d/'information_state.npz'))
def stat(name,c,v,w):
    n=np.bincount(c,w);t=np.bincount(c,v*w)
    lo,hi=np.quantile((B@t)/(B@n),[.025,.975])
    print(name,'%+.6f [%.6f, %.6f] %d/25'%(t.sum()/n.sum(),lo,hi,sum(t>0)))
    return lo
for k,n in [('q',len(s)),('g',len(g))]:
    m=f[k]
    assert m.shape==(n,) and (m>=.99999).all() and (m<=65040.1).all()
    print(k,'B percentiles 1 10 25 50 75 90 99',np.round(np.percentile(m,[1,10,25,50,75,90,99]),4))
a=np.load(d/'refine_swap.npz');i,j=a['idx'].T
left=np.where(a['lower'],i,j);right=np.where(a['lower'],j,i);c=g[i]
m=f['g'].astype(float)
h=stat('correctly orders winner probability, %',c,50*(1+np.sign(m[right]-m[left])),a['weight'])
stat('log B high - low',c,np.log(m[right]/m[left]),a['weight'])
print('screen',h>50)
x=f['x'];z=np.load(d/'refine_audit.npz')['candidate']
assert x.shape==(len(y),6) and np.isfinite(x).all()
assert (x[:,0]+4e-7>=x[:,2]).all() and (x[:,0]-4e-7<=x[:,3]).all()
print('L2 AP P100 low high',np.round(100*x[:,:4].mean(0),6))
stat('L2 - z mAP',y,100*(x[:,0]-z[:,0]),np.ones(len(y)))
wt=1/np.bincount(s)[s]
def src(x):return (x[:,4]+.5*x[:,5])/99
stat('L2 source %',y,100*src(x),wt)
stat('L2 - z source pp',y,100*(src(x)-src(z)),wt)
