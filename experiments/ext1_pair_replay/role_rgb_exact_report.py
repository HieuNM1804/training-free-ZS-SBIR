from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return sha256(f.read_bytes()).hexdigest()
f=np.load(d/'role_rgb_exact.npz');r=np.load(d/'native_support.npz')
assert f['code']==sha(p.with_name('role_rgb_exact.py')) and f['native']==sha(d/'native_support.npz')
assert f['ck']==r['ck']
print(f['gpu'],f['code'],sha(d/'role_rgb_exact.npz'))
X=f['x'];assert X.shape==(2,7) and np.isfinite(X).all()
np.testing.assert_array_equal(X[:,0],[len(r['s']),len(r['g'])]);np.testing.assert_array_equal(X[:,0],[14179,17100])
assert (X[:,1]==0).all() and (X[:,2:]>=0).all() and (X[:,5:]<1e-5).all()
print('checkpoint',f['ck'])
for k,row,bad in zip(['sketch','photo'],X,f['bad'],strict=True):
    print('%s n=%d bytes-verified CPU-pipeline=%.9g CLS=%.9g prefix=%.9g CPU-vs-GPU=%.9g GPU-CLS=%.9g GPU-prefix=%.9g CPU-CLS-exceed=%d'%(k,*row,bad))
