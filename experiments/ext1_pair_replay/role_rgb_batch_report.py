"""Check saved independent RGB and reference results against the two text batch sizes."""
from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return sha256(f.read_bytes()).hexdigest()
f=np.load(d/'role_rgb_batch.npz');api=np.load(d/'role_rgb_api.npz')['x'][1]
assert f['rgb']==sha(d/'role_rgb_api.npz') and f['code']==sha(p.with_name('role_rgb_batch.py'))
reference=np.load(d/'refine_measure.npz')['x'][:,:2]
np.testing.assert_array_equal(reference[:,0],np.load(d/'role_anova_ref.npz')['ap'][0])
np.testing.assert_array_equal(api[:,1],reference[:,1]);diff=abs(api[:,0]-reference[:,0]);n=np.count_nonzero(diff);m=diff.max()
np.testing.assert_array_equal(f['rows'],np.array([[n,0,0,m,0],[0,n,0,0,m]]))
print(f['gpu'],f['code'],sha(d/'role_rgb_batch.npz'))
print('64 and 512, AP mismatches relative to original and RGB, P100 mismatches relative to RGB')
print(f['rows'][:,:3].astype(int));print('max AP difference',m)
