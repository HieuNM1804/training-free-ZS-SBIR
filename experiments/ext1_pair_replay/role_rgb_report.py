"""Check the Ext1 RGB replay and report the largest absolute errors."""
from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return sha256(f.read_bytes()).hexdigest()
f=np.load(d/'role_rgb.npz');r=np.load(d/'native_support.npz')
assert f['code']==sha(p.with_name('role_rgb.py')) and f['native']==sha(d/'native_support.npz')
assert f['ck']==r['ck']
print(f['gpu'],f['code'],sha(d/'role_rgb.npz'))
X=f['x'];assert X.shape==(2,4) and np.isfinite(X).all()
np.testing.assert_array_equal(X[:,0],[len(r['s']),len(r['g'])]);np.testing.assert_array_equal(X[:,0],[14179,17100])
assert (X[:,1]==0).all() and (X[:,2:]>=0).all() and (X[:,2:]<1e-5).all()
print('checkpoint',f['ck'])
for k,row in zip(['sketch','photo'],X):
    print('%s n=%d byte-equal input=%.8g CLS=%.8g prefix=%.8g'%(k,*row))
