"""Cross-query overlap of AP loss. Post-hoc diagnostic on frozen Ext-1 results."""
from pathlib import Path
import numpy as np,hashlib
D=Path(__file__).resolve().parents[2]/'docs/results/ext1-pair-replay';p=D/'gram_common.npz'
assert hashlib.sha256(p.read_bytes()).hexdigest()=='4c2f0ceb45e429010e4a258bbffc988a4b9180299b0732cfc1e39012e446395d'
z=np.load(D.parent/'ext1-visual-error-audit/results/zero.npz');y=z['class_id'];g=z['photo_class'];x=np.load(p)['x']
assert x.shape==(3,14179,25) and np.min(x)>=0 and not x[:,np.arange(len(y)),y].any()
m=np.stack([x[:,y==k].mean(1) for k in range(25)],1)
i,j=np.triu_indices(25,1);keep=(np.arange(25)!=i[:,None])&(np.arange(25)!=j[:,None]);assert (keep.sum(1)==23).all()
w=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000);h=(w[:,i]*w[:,j]).astype(float);h/=h.sum(1,keepdims=True)
def show(key,v):
    omit=np.array([v[(i!=k)&(j!=k)].mean() for k in range(25)])
    print(key,'%.6f [%.6f, %.6f] omit [%.6f, %.6f]'%(v.mean(),*np.quantile(h@v,[.025,.975]),omit.min(),omit.max()))
for name,scale in [('class',1),('per-photo',np.bincount(g))]:
    def dist(k):
        cost=(m[:,k]/scale)*keep
        return cost/cost.sum(2,keepdims=True)
    a,b=dist(i),dist(j);prob=100*(a*b).sum(2)
    np.testing.assert_allclose(a.sum(2),1);np.testing.assert_allclose(b.sum(2),1)
    print(name,'uniform %.6f'%(100/23))
    for k,key in enumerate('FgA'):show(key,prob[k])
    for l,r in [(0,2),(0,1),(1,2)]:
        show('FgA'[r]+' minus '+'FgA'[l],prob[r]-prob[l]);show('alignment of changes',100*((a[r]-a[l])*(b[r]-b[l])).sum(1))
