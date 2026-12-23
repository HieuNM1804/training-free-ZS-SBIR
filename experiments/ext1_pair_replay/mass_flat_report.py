"""Does matching attention concentration reproduce the photo gain?"""
from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
sha=lambda path:sha256(path.read_bytes()).hexdigest()
f=np.load(d/'mass_flat.npz');s=np.load(d/'mass_swap.npz');y=s['y']
assert sha(d/'mass_flat-plan.md')=='90bb7bd9508ae2eaf7ab8f46bfeb229d8bec11251005c70f4c1ed3842bc4396e'
assert f['code']==sha(p.with_name('mass_flat.py'))
for k in ['source','photo','sketch','evaluator']:assert f[k]==s[k]
np.testing.assert_array_equal(y,f['y'])
x=f['ap'].astype(float);assert x.shape==(3,14179,2) and np.isfinite(x).all()
np.testing.assert_allclose(x[1],s['ap'][1,1],rtol=0,atol=3e-7)
print(f['gpu'],f['code'],sha(d/'mass_flat.npz'));print('U C M',x.mean(1)*100)
w=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000);n=np.bincount(y)
checks=[]
for j,metric in enumerate(['AP','P100']):
    U,C,M=x[:,:,j];G=s['ap'][1,0,:,j].astype(float);print(metric)
    for name,z in [('C minus U',C-U),('C minus M',C-M),('M minus G',M-G),('C minus G',C-G)]:
        t=np.bincount(y,z);lo,hi=np.quantile(100*(w@t)/(w@n),[.025,.975]);print('%s %+.6f [%+.6f,%+.6f] %d/25'%(name,100*z.mean(),lo,hi,sum(t>0)))
        if j==0 and name in ('C minus U','C minus M'):checks.append(lo>0)
print('gate',all(checks))
