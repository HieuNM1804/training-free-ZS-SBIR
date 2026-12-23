from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return sha256(f.read_bytes()).hexdigest()
f=np.load(d/'role_rgb_patch.npz');a=np.load(d/'role_rgb_exact.npz')
for key,stem in [('code','role_rgb_patch'),('radial','radial')]:assert f[key]==sha(p.with_name(stem+'.py'))
assert f['rgb']==sha(d/'role_rgb_exact.npz') and f['ck']==a['ck']
np.testing.assert_array_equal(f['x'][:,0],[14179,17100]);np.testing.assert_array_equal(f['x'][:,0],a['x'][:,0]);assert (f['x'][:,1:]==0).all()
print(f['gpu'],f['code'],sha(d/'role_rgb_patch.npz'))
print('RGB reference',f['rgb'],'freeze',f['freeze'])
for tag,row in zip(['sketch','photo'],f['x'],strict=True):print('%s count %d attention %.8g value %.8g'%(tag,*row))
