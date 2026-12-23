from pathlib import Path
from itertools import permutations
import numpy as np, hashlib
here=Path(__file__).resolve();d=here.parents[2]/'docs/results/ext1-pair-replay'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(d/'magnitude-plan.md')=='9aaaf545f56290a887221882197f6c1edd1c9b86c5762ca63c7300e4e546a48f'
r=np.load(d/'magnitude.npz');old=np.load(d/'cross_reader.npz')
assert r['code']==sha(here.with_name('magnitude.py')) and r['old']==sha(d/'cross_reader.npz')
assert r['err']<1e-5 and r['err2']<1e-6
print(sha(d/'magnitude.npz'),r['gpu'],r['err'],r['err2'])
y=np.load(d.parent/'ext1-visual-error-audit/results/zero.npz')['class_id'];n=np.bincount(y);w=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
def show(k,x):
    h=np.bincount(y,weights=x);ci=np.quantile((w@h)/(w@n),[.025,.975]);print(k,'%.6f [%.6f, %.6f] positive %d/25'%(x.mean(),*ci,(h>0).sum()));return ci[0]
x=100*np.stack([r[format(i,'03b')].astype(float) for i in range(8)])
assert x.shape==(8,14179,2) and np.isfinite(x).all()
for i,row in enumerate(x):
    key=format(i,'03b');print(key,np.round(row.mean(0),6),'ties',r[key+'_tie'])
for i,key in enumerate(('NF','FF')):
    z=old[key+'_spread'];np.testing.assert_allclose(r['ratio'][:,i],z[0]/z[1],atol=1e-9)
    np.testing.assert_array_equal(x[i*7,:,0],100*old[key+'_base'][:,0].astype(float))
    print('hit deviation',np.sum(x[i*7,:,1]!=100*old[key+'_base'][:,3].astype(float)))
for col in (0,1):
    a=x[:,:,col];phi=np.zeros((3,len(y)));print('AP' if col==0 else 'source')
    for order in permutations(range(3)):
        u=0
        for k in order:
            v=u+(4>>k);phi[k]+=(a[v]-a[u])/6;u=v
    np.testing.assert_allclose(phi.sum(0),a[7]-a[0],atol=1e-10)
    for k,v in zip('RDa',phi):show(k,v)
    low=[show('double a - total',2*phi[2]-a[7]+a[0])]+[show('a @'+format(i,'03b'),a[i+1]-a[i]) for i in range(0,8,2)]
    print('majority gate',bool(min(low)>0))
