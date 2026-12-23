"""Strict full-gallery source comparisons, retaining every original rank."""
from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(x):return sha256(x.read_bytes()).hexdigest()
r=np.load(d/'native_support.npz');ref=np.load(d/'role_orderdomains.npz')
g=r['g'];s=r['s'];y=g[s];m=np.bincount(g)[y];n=np.bincount(y);weight=1/np.bincount(s)[s]
assert len(s)==14179 and len(g)==17100 and np.unique(s).size==2500
f=np.load(d/'role_poolcontrols.npz')
assert sha(d/'role_poolcontrols-plan.md')=='2005766a609d81cc18d0f1aca7e0a917da91536f9100c0dc1444a588f2a35454'
assert f['code']==sha(p.with_name('role_poolcontrols.py')) and f['err']<1e-6
assert f['pref']==sha(p.with_name('role_preference.py'))
for k in ['n','rm','ck','ref','ev']:np.testing.assert_array_equal(f[k],ref[k])
names=['B1','product','fixed','R','z'];np.testing.assert_array_equal(f['names'],names)
X=f['sums'].astype(float);assert X.shape==(5,len(s),7) and (X>=0).all() and (X<=1).all()
np.testing.assert_array_equal(X[-1],np.load(d/'role_poolrank_strict.npz')['sums'][1])
print(f['gpu'],sha(d/'role_poolcontrols.npz'),f['err'])
refs=[r['B'],np.load(d.parent/'fixed-prefix-routing/results/compare-sketchy_1.npz')['product'],
      np.load(d.parent/'ext1-visual-error-audit/results/zero.npz')['ap_p'],
      np.load(d/'radial.npz')['a'][3],np.load(d/'refine_audit.npz')['candidate']]
for name,a,b in zip(names,X,refs,strict=True):
    diff=abs(a[:,0]-b[:,0]);print(name,'AP replay mean/max abs',diff.mean(),diff.max())
    assert diff.mean()<2e-6 and diff.max()<(2e-4 if name=='product' else 1e-6)
np.testing.assert_allclose(X[:,:,0],(100*X[:,:,1]+(m-100)*X[:,:,2])/m,atol=2e-7)
np.testing.assert_allclose(X[:,:,6],(99*X[:,:,3]+(m-100)*X[:,:,4])/(m-1),atol=2e-7)
print('query means AP Psource Pother own-source own-other source-other own-all',X.mean(1)*100)

# Each source is equally weighted in this diagnostic, not in official mAP.
np.testing.assert_allclose(np.bincount(y,weight),100)
boot=np.random.default_rng(42).multinomial(25,[.04]*25,5000)
def summarize_pool(key,x):
    c=np.bincount(y,x*weight)
    u=boot@c/25
    lo,hi=np.quantile(u,[.025,.975]);print(key,'%.5f [%.5f, %.5f] %d'%(c.mean(),lo,hi,(c>0).sum()))
    return u
print('equal-source means')
for name,a in zip(names,X):
    print(name,np.round(weight@a/25,6))
    summarize_pool(name+' own pool delta',a[:,4]-a[:,3]);summarize_pool(name+' within vs group',a[:,4]-a[:,5])
for i,k in [(4,0),(4,1),(4,3),(3,2)]:
    a=X[i]-X[k];print(names[i],'minus',names[k])
    for j,name in enumerate(['AP','src precision','other precision','own-source','own-other','different source-other','own-all']):summarize_pool(name,a[:,j])
    summarize_pool('gap by opponent',a[:,4]-a[:,3]);summarize_pool('own vs other sources against same distractors',a[:,4]-a[:,5]);summarize_pool('gain gap AP components',a[:,1]-a[:,2])
    c=100*np.bincount(y,a[:,0]);t=boot@c/(boot@n);print('official AP delta',c.sum()/len(y),np.quantile(t,[.025,.975]))
