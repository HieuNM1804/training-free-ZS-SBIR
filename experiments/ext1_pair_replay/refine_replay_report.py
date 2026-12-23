from hashlib import sha256
from pathlib import Path
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return sha256(f.read_bytes()).hexdigest()
f=np.load(d/'refine_replay.npz')
for k,file in [('code','refine_replay'),('api','refine_descriptor'),('rm','refine_measure')]:
    assert f[k]==sha(p.with_name(file+'.py'))
assert f['ref']==sha(d/'native_support.npz')
e=f['errors']
np.testing.assert_array_equal(e[:,0],[14179,17100])
assert e.shape==(2,3) and np.isfinite(e).all() and (e[:,1]==0).all() and e[:,2].max()<1e-5
print(f['gpu'],f['code'],f['api'],sha(d/'refine_replay.npz'))
print('rows, max error against MVP batches, max error first row per batch alone')
for name,t in zip(('sketch','photo'),e):
    print(name,int(t[0]),*t[1:])
