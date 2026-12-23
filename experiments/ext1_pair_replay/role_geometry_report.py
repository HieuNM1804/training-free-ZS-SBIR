"""Use only saved class Grams and source moments. No learned alignment."""
from hashlib import sha256
from pathlib import Path
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return sha256(f.read_bytes()).hexdigest()
f=np.load(d/'role_geometry.npz');r=np.load(d/'native_support.npz')
assert sha(d/'role_geometry-plan.md')=='eb8475ca31f77be38f199b29f54ca0cd62b9c535b56d96a42e9bbb2feeca19f0'
for k,v in [('code','role_geometry'),('ang','role_angular'),('rm','refine_measure')]:assert f[k]==sha(p.with_name(v+'.py'))
assert f['ck']==r['ck'] and f['ref']==sha(d/'native_support.npz')
np.testing.assert_equal(f['n'],np.bincount(r['g'][r['s']]))
G=f['gram'];M=f['mom'];assert G.shape==(9,50,50) and M.shape==(9,25,3)
assert np.linalg.eigvalsh(G).min()>-1e-8 and np.all(M[:,:,2]**2<=M[:,:,0]*M[:,:,1]+1e-15)
b=np.load(d/'role_wordbias.npz')['gram'];ix=np.r_[0:25,26:51]
np.testing.assert_allclose(G[7],b[np.ix_(ix,ix)],atol=1e-5,rtol=1e-5)
w=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,[.04]*25,5000)])/25

def calc(g,m):
    a,b,c=g[:25,:25],g[25:,25:],g[:25,25:]
    def mass(x):return ((w@x)*w).sum(1)
    def cov(x):return w@x.diagonal()-mass(x)
    def dot(x,y):return mass(x*y)-2*(w*(w@x)*(w@y)).sum(1)+mass(x)*mass(y)
    A,B,C=cov(a),cov(b),cov(c);l,h,j=(w@m).T
    return np.stack([mass(a+b-c-c.T),A+B-2*C,50*C/24,2*C/(A+B),C/(A*B)**.5,
                     dot(a,b)/(dot(a,a)*dot(b,b))**.5,j/(l*h)**.5],1)
print(f['gpu'],sha(d/'role_geometry.npz'));print('gap residual contrast norm-contrast alignment CKA source')
X=np.stack([calc(g,m) for g,m in zip(G,M)]).reshape(3,3,len(w),7)
for j,name in enumerate(['CLS','logits','z']):
    print(name,X[:,j,0].round(7))
    for i,k in enumerate(['attention','MLP']):
        delta=X[i+1,j,:,4:]-X[i,j,:,4:];q=np.quantile(delta[1:],[.025,.975],0)
        print(k,' '.join('%+.5f [%.5f,%.5f]'%v for v in zip(delta[0],*q)))
