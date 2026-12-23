from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return sha256(f.read_bytes()).hexdigest()
assert sha(d/'native_ties-plan.md')=='faf63c3e976c956edd4c9142f47fb76b87ddb8dd8ef4b41a9c9e2d2a63027902'
r=np.load(d/'native_support.npz');f=np.load(d/'native_ties.npz')
assert f['code']==sha(p.with_name('native_ties.py')) and f['ref']==sha(d/'native_support.npz')
print(f['gpu'],f['code'],sha(d/'native_ties.npz'))
g=r['g'];y=g[r['s']]
boot=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
for k in ('W','N'):
    base=r[k][:,0];low,high=f[k].T
    assert np.all(low<=high) and np.all(low<=base+4.e-7) and np.all(base<=high+4.e-7)
    print(k,'min/official/max',np.round(100*np.mean([low,base,high],axis=1),6),'max width',100*(high-low).max())
for h in range(2):
    z=f['N'][:,h]-f['W'][:,1-h]
    v=100*(boot@np.bincount(y,z))/(boot@np.bincount(y))
    print('N-W extreme',h,100*z.mean(),np.quantile(v,[.025,.975]))
