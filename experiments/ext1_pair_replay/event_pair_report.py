"""Test the concentration explanation before testing a set-valued descriptor."""
from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return sha256(f.read_bytes()).hexdigest()
assert sha(d/'event_pair-plan.md')=='90b4d629b96bca986f8e1b4e8d3b3e79c27d0840a93dfcb7953ebdee3d507c95'
r=np.load(d/'native_support.npz');f=np.load(d/'event_pair.npz')
assert f['code']==sha(p.with_name('event_pair.py')) and f['ref']==sha(d/'native_support.npz')
assert f['nt']==sha(p.with_name('native_ties.py')) and f['rm']==sha(p.with_name('refine_measure.py'))
assert f['err']<1e-10 and f['minimum']>0
s=r['s'];g=r['g'];y=g[s];x=f['x']
assert np.isfinite(x).all() and x.shape==(14179,2,10)
np.testing.assert_array_equal(x[:,0,0],np.bincount(g)[y])
np.testing.assert_array_equal(x[:,1,0],np.ones(len(y)))
np.testing.assert_allclose(x[:,:,4]-x[:,:,6],x[:,:,8],atol=1.e-11,rtol=0)
print(f['gpu'],f['code'],sha(d/'event_pair.npz'),'min diversity and error',f['minimum'],f['err'])
B=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
gates=[]
for k,tag in enumerate(['category','source']):
    a=x[:,k];keep=a[:,1]>0
    if k:
        cnt=np.bincount(s[keep],minlength=len(g))
        weights=keep/np.maximum(1,cnt[s])
    else:weights=keep.astype(float)
    print(tag,'n queries, n sources, matched / eligible, coverage',sum(keep),len(np.unique(s[keep])),int(a[:,1].sum()),int(a[:,0].sum()),np.mean(a[:,1]/a[:,0]))
    def stat(label,v,ref=0.):
        c=np.bincount(y,v*weights);n=np.bincount(y,weights)
        assert len(n)==25 and n.min()>0
        lo,hi=np.quantile((B@c)/(B@n),[.025,.975])
        print(label,'%+.7f [%.7f,%.7f] %d/25'%(c.sum()/n.sum(),lo,hi,sum(c>ref*n)))
        return lo>ref
    stat('exact matches',a[:,2]);stat('log span',a[:,3])
    for j,name in [(4,'joint'),(6,'photo'),(8,'conditional')]:
        yes=stat(name+' log gap',a[:,j]);win=stat(name+' win',a[:,j+1],.5)
        if j==8:gates.extend([yes,win])
print('distinct-event gate',all(gates))
