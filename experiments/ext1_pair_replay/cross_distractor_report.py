from pathlib import Path
import hashlib,numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay';sha=lambda t:hashlib.sha256(t.read_bytes()).hexdigest()
assert sha(d/'cross_distractor-plan.md')=='eb5d42abdd66bfef7dbb8737f4b958f1fcebe836be78d5fb8affb3663822baa9'
a=np.load(d/'cross_distractor.npz');x=a['x']*100;j=a['j'];b=np.load(d/'word_collision.npz');y,L,G=[b[k] for k in ('y','gl','gt')]
assert a['code']==sha(p.with_name('cross_distractor.py')) and a['base']==sha(d/'word_collision.npz') and x.shape==(14179,11)
r=np.load(d/'matched_read.npz')['x'];np.testing.assert_array_equal(j,r[:,4]);assert (L[j]!=y).all() and np.isfinite(x).all()
assert abs(x[:,0]+r[:,20]*100-100).max()<.0001 and (x[:,1]<=x[:,0]+1e-8).all()
h=np.zeros((25,len(L)),bool);h[y,j]=1;counts=h.sum(0);flag=counts[None]-h.astype(int)>0
np.testing.assert_array_equal(x[:,2],100*(counts[j]>1))
for k,key in [(5,L),(8,L*601+G)]:
 for c in range(25):
    prob=np.bincount(key,weights=flag[c])/np.maximum(1,np.bincount(key));np.testing.assert_allclose(x[y==c,k],100*prob[key[j[y==c]]])
w=np.random.default_rng(42).multinomial(25,np.ones(25)/25,5000);N=np.bincount(y)
def show(label,v):
 t=np.bincount(y,v);ci=np.quantile((w@t)/(w@N),[.025,.975]);print(label,'%.6f [%.6f %.6f] %d/25'%(v.mean(),*ci,(t>0).sum()))
print(a['gpu'],np.bincount(counts));show('other classes',counts[j]-1)
for k in range(11):show(k,x[:,k])
for k in (5,8):
 for t in range(3):show('excess %d %d'%(k,t),x[:,2+t]-x[:,k+t])
show('different word',x[:,3]-x[:,9]-x[:,4]+x[:,10])
