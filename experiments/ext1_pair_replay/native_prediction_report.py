from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return sha256(f.read_bytes()).hexdigest()
assert sha(d/'native_prediction-plan.md')=='57001e98157dfdb569e4f54241deac4e0755e785057af67cd1561fd507c25985'
f=np.load(d/'native_prediction.npz');r=np.load(d/'native_support.npz')
assert f['ot']==sha(p.with_name('opposite_text.py')) and f['nt']==sha(p.with_name('native_ties.py'))
assert f['code']==sha(p.with_name('native_prediction.py')) and f['ref']==sha(d/'native_support.npz')
assert f['err'].max()<1e-8
print(f['gpu'],f['code'],sha(d/'native_prediction.npz'),f['err'])
g=r['g'];s=r['s'];y=g[s];idx,inv,counts=np.unique(s,return_inverse=True,return_counts=True)
assert len(idx)==2500
B=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
def stat(name,c,v):
    n=np.bincount(c);t=np.bincount(c,v)
    lo,hi=np.quantile((B@t)/(B@n),[.025,.975])
    print(name,'%+.6f [%.6f, %.6f] %d/25'%(v.mean(),lo,hi,sum(t>0)))
    return lo>0
def rows(k):
    x=f[k];assert x.shape==((len(y) if k=='q' else len(idx)),7)
    assert x[:,6].min()>0 and x[:,6].max()<=1 and np.isfinite(x).all()
    print(k,'mass',np.round(x[:,6].mean(),6))
    return x[:,:6]/x[:,6:7]
q=rows('q');z=rows('g')
qs=np.zeros_like(z)
np.add.at(qs,inv,q/counts[inv,None])
assert len(qs)==2500
passed=[]
for key,c,x in [('q',y,q),('q averaged',g[idx],qs),('g',g[idx],z)]:
    print(key)
    for j,name in enumerate(('other class','same class','same sources')):
        a,b=x[:,2*j:2*j+2].T
        stat(name+' same template',c,a)
        h=stat(name+' opposite template',c,b);u=stat(name+' difference',c,b-a)
        if key=='q' and j<2:passed.extend([h] if not j else [h,u])
for j,name in enumerate(('other class','same class','same sources')):
    yes=stat('asymmetry '+name,g[idx],qs[:,2*j+1]-z[:,2*j+1])
    if j:passed.append(yes)
print('MVP screen',passed,all(passed))
