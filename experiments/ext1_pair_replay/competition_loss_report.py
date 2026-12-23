from pathlib import Path
import hashlib, numpy as np
p=Path(__file__).resolve(); d=p.parents[2]/'docs/results/ext1-pair-replay'
sha=lambda x: hashlib.sha256(x.read_bytes()).hexdigest()
assert sha(d/'competition_loss-plan.md')=='4c533a5e55482c51c9eb65c577a758001b05133830b4d9b53e5c3a6947eeefe3'
a=np.load(d/'competition_loss.npz');b=np.load(d/'word_collision.npz');x=a['x']*100;y=a['y']
assert a['code']==sha(p.with_name('competition_loss.py')) and a['test']<1e-9 and a['err']<1e-5
for k in ('tokens','weights','evaluator','y'):np.testing.assert_array_equal(a[k],b[k])
assert x.shape==(14179,8) and x.min()>=0 and np.isfinite(x).all()
np.testing.assert_allclose(x.reshape(-1,2,4).sum(2),100,atol=1e-10,rtol=0)
e=abs(a['ap'][:,0]-b['ap'][:,0]);print(sha(d/'competition_loss.npz'),a['gpu'],a['cache']);print('original err',e.mean(),e.max(),'logit check',a['test'])
assert e.mean()<2e-5
print('official',a['ap'].mean(0,dtype=float)*100,'double max AP diff (points)',abs(a['ap'][:,0].astype(float)*100-x[:,3]).max())
w=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
def show(name,t):
    v=np.bincount(y,t);n=np.bincount(y);ci=np.quantile((w@v)/(w@n),[.025,.975]);print(name,'%.6f [%.6f, %.6f] positive %d/25'%(t.mean(),*ci,(v>0).sum()));return ci[0]
for k,u in zip(('W only agree','W only differ','both W','AP W','N only agree','N only differ','both N','AP N'),x.T):show(k,u)
for k,v in [('W only',x[:,0]+x[:,1]),('N only',x[:,4]+x[:,5]),('common rank shift',x[:,2]-x[:,6])]:show(k,v)
delta=x[:,7]-x[:,3];np.testing.assert_allclose(delta,x[:,:3].sum(1)-x[:,4:7].sum(1),atol=1e-10)
lo=show('N minus W',delta);print('continue',bool(lo>0 and delta.mean()>=1.5))
