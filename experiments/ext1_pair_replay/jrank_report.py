from pathlib import Path
import hashlib,numpy as np
here=Path(__file__).resolve();d=here.parents[2]/'docs/results/ext1-pair-replay'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(d/'jrank-plan.md')=='a37927c4d5f389f9763cdbe25605590dff4b28bcabbd012f4730ea5fd6b7c12e'
r=np.load(d/'jrank.npz');a=np.load(d/'jeffreys.npz');z=np.load(d.parent/'ext1-visual-error-audit/results/zero.npz')
assert r['code']==sha(here.with_name('jrank.py')) and r['ref']==sha(d/'jeffreys.npz') and r['err']<1e-5
np.testing.assert_array_equal(r['y'],z['class_id']);y=r['y'];ap=r['aps'];g=r['groups'].astype(float);v=r['initial'];names=r['names']
err=abs(ap-np.stack([z['ap_p'][:,0],a['ap'][:,0]],1)).max(0);print(sha(d/'jrank.npz'),r['gpu'],r['err'],err)
assert g.shape==(14179,4,25) and (err<1e-5).all() and not g[np.arange(len(y)),:,y].any()
w=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000);n=np.bincount(y)
def show(key,t):
    h=np.bincount(y,weights=t);ci=np.quantile((w@h)/(w@n),[.025,.975]);print(key,'%.6f [%.6f, %.6f] positive %d/25'%(t.mean(),*ci,(h>0).sum()))
for label,m in [('position',g.sum(2)),('identity',v),('movement',r['move'])]:
    if label!='movement':np.testing.assert_allclose(m.sum(1),ap[:,1]-ap[:,0],atol=2e-7);m=100*m
    for j,t in enumerate(m.T):show(label+' '+str(j+1),t)
show('total',100*(ap[:,1]-ap[:,0]));t=100*g.sum(1)
for k in np.argsort(t.mean(0)):show(names[k],t[:,k])
