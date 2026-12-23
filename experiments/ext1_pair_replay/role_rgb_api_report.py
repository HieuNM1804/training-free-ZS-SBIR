"""Compare the independent RGB extraction against saved metrics for every Ext1 query."""
from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return sha256(f.read_bytes()).hexdigest()
f=np.load(d/'role_rgb_api.npz')
for k,t in [('api','rgb_inference'),('code','role_rgb_api'),('rd','refine_descriptor')]: assert f[k]==sha(p.with_name(t+'.py'))
assert f['ck']==np.load(d/'role_rgb_exact.npz')['ck']
x=f['x'];diff=f['diff'];assert x.shape==(2,14179,2) and np.isfinite(x).all() and np.isfinite(diff).all()
assert diff.shape==(2,2,2) and (diff>=0).all()
print(f['gpu'],f['api'],sha(d/'role_rgb_api.npz'))
for i,(tag,ref) in enumerate([('R',np.load(d/'radial.npz')['a'][3]),('z',np.load(d/'refine_measure.npz')['x'])]):
    delta=x[i]-ref[:,:2]
    print(tag,'mAP P100',np.round(x[i].mean(0)*100,7))
    print('changed queries',np.count_nonzero(delta,axis=0),'max error',abs(delta).max(0),'avg pp',100*delta.mean(0))
    print('photo/sketch single vs batch, reordered batch',diff[i])
    assert abs(delta.mean(0)[0])*100<.001
