"""Strict full-gallery source comparisons, retaining every original rank."""
from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(x):return sha256(x.read_bytes()).hexdigest()
r=np.load(d/'native_support.npz');ref=np.load(d/'role_orderdomains.npz')
g=r['g'];s=r['s'];y=g[s];m=np.bincount(g)[y];n=np.bincount(y);weight=1/np.bincount(s)[s]
assert len(s)==14179 and len(g)==17100 and np.unique(s).size==2500
for name,expected in [('role_poolrank','0de26ab4c57bee5ae7bdb34cf86af725e063fcb51f77361afcf413e7152ffae8'),('role_poolrank_strict','cef289e57f57a332a5ef848454bb01ac5ba5a62e5ffed38713d51b397f67e940')]:
    f=np.load(d/(name+'.npz'));assert sha(d/(name+'-plan.md'))==expected
    assert f['code']==sha(p.with_name(name+'.py')) and f['err']<1e-6
    for k in ['n','spec','rm','ck','ref','ev','ang']:np.testing.assert_array_equal(f[k],ref[k])
    print(name,f['gpu'],sha(d/(name+'.npz')),f['err'])
    if name=='role_poolrank':
        old=f['sums'].astype(float);old[:,:,3]-=1/99;old[:,:,6]-=1/(m-1)
X=f['sums'].astype(float);assert X.shape==(3,len(s),7) and (X>=0).all() and (X<=1).all()
print('max strict replay deviation',abs(X-old).max())
np.testing.assert_allclose(X,old,atol=2e-7,rtol=0)
np.testing.assert_allclose(X[:,:,0],(100*X[:,:,1]+(m-100)*X[:,:,2])/m,atol=2e-7)
np.testing.assert_allclose(X[:,:,6],(99*X[:,:,3]+(m-100)*X[:,:,4])/(m-1),atol=2e-7)
for k,j in [(0,1),(1,3)]:np.testing.assert_allclose(np.bincount(y,X[k,:,0])/n,ref['sums'][j,:,0]/n,atol=1e-6)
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
for name,a in zip(['before','z','CLS'],X):
    print(name,np.round(weight@a/25,6))
    summarize_pool(name+' own pool delta',a[:,4]-a[:,3]);summarize_pool(name+' within vs group',a[:,4]-a[:,5])
for k,tag in [(0,'order'),(2,'z minus CLS')]:
    a=X[1]-X[k];print(tag)
    for j,name in enumerate(['AP','src precision','other precision','own-source','own-other','different source-other','own-all']):summarize_pool(name,a[:,j])
    summarize_pool('gap by opponent',a[:,4]-a[:,3]);summarize_pool('own vs other sources against same distractors',a[:,4]-a[:,5]);summarize_pool('gain gap AP components',a[:,1]-a[:,2])
    c=100*np.bincount(y,a[:,0]);t=boot@c/(boot@n);print('official AP delta',c.sum()/len(y),np.quantile(t,[.025,.975]))
