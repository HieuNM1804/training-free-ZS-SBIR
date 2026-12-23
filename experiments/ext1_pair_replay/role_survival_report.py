"""Reproduce the fixed photo survival test and compare paired effects."""
from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(path):return sha256(path.read_bytes()).hexdigest()
f=np.load(d/'role_survival.npz');r=np.load(d/'role_metricshift.npz')
assert sha(d/'role_survival-plan.md')=='031fb9ebae1c6acd8ec0c13f1e99570abb3f02073944e0f158eef05f38284903'
for key,v in [('code','role_survival'),('rm','refine_measure')]:assert f[key]==sha(p.with_name(v+'.py'))
for k in ['n','ev','ref']:np.testing.assert_array_equal(f[k],r[k])
assert f['err'].max()<1e-6 and f['res'].shape==(17100,) and f['res'].min()>0 and f['res'].max()<=1+1e-10
assert f['tags'].tolist()==['z','survive','pre','mid']
X=f['sums']*100;n=f['n'];assert X.shape==(4,25,4) and n.sum()==14179
np.testing.assert_allclose(X[0],100*r['sums'][-1],atol=1e-6,rtol=0)
print(f['gpu'],sha(d/'role_survival.npz'),f['err'].max(),f['res'].max())
print('mAP P100 mAP200 P200')
for tag,a in zip(f['tags'],X):print(tag,(a.sum(0)/n.sum()).round(6))
rng=np.random.default_rng(42);w=rng.multinomial(25,[.04]*25,5000)
for i,j in [(1,0),(1,2),(1,3),(2,0),(3,0)]:
    a=(X[i]-X[j])[:,[0,2]];lo,hi=np.quantile(w@a/(w@n)[:,None],[.025,.975],axis=0)
    print(f['tags'][i],'-',f['tags'][j],' '.join('%+.5f [%.5f,%.5f] %d'%t for t in zip(a.sum(0)/n.sum(),lo,hi,(a>0).sum(0))),'both',int((a>0).all(1).sum()))

assert f['ang']==sha(p.with_name('role_angular.py'))
print('mass',np.quantile(f['res'],[0,.25,.5,.75,1]))
for k in range(256):
    m=2+k%13;x,y=rng.lognormal(size=(2,m));x/=x.sum();y/=y.sum()
    if not k%5:y=x.copy()
    order=np.argsort(x/y);a,b=x[order],y[order]
    w=1/(np.cumsum(a[::-1])[::-1]/a+np.r_[0,np.cumsum(b[:-1])]/b)
    brute=1/np.maximum(x[None,:]/x[:,None],y[None,:]/y[:,None]).sum(1)
    np.testing.assert_allclose(w,brute[order],atol=1e-13,rtol=1e-13)
print('256 exact diagonal comparisons OK')
