"""Ext-1. Predict changed preference on all pairs, without changing retrieval."""
from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
f=np.load(d/'mass_self.npz');g=np.load(d/'mass_vote.npz');meta=np.load(d/'word_collision.npz')
assert f['code']==sha256(p.with_name('mass_self.py').read_bytes()).hexdigest()
for key in ['source','evaluator']:assert f[key]==g[key]
assert f['x'].shape==(17100,2) and np.isfinite(f['x']).all()
h=np.diff(f['x'].astype(float),axis=1).ravel();src=meta['src'];lab=meta['gl'][src]
i,n,j,m,r,_=g['x'].transpose(3,0,1,2);c=i/n+j/m-1
aa,bb=np.triu_indices(100,1);direction=[]
for k in range(25):
    ids,num=np.unique(src[lab==k],return_counts=True)
    for mode in range(2):
        np.testing.assert_array_equal(n[k,mode],num[aa]);np.testing.assert_array_equal(m[k,mode],num[bb])
    direction.append(np.sign(h[ids[aa]]-h[ids[bb]]))
u=np.stack(direction);assert u.shape==(25,4950)
print(f['code'],f['gpu'],sha256((d/'mass_self.npz').read_bytes()).hexdigest());print('ties',sum((u==0).flatten()))
w=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000);passed=True
for name,v in [('own',c),('other',r)]:
    wins=(1+u[:,None,:]*v).mean(2)*50
    change=wins[:,1]-wins[:,0];lo,hi=np.quantile(w@change/25,[.025,.975])
    print('%s B %.6f C %.6f change %+.6f [%+.6f,%+.6f] %d/25'%(name,*wins.mean(0),change.mean(),lo,hi,sum(change>0)));passed=passed and lo>0
print('gate',bool(passed))
