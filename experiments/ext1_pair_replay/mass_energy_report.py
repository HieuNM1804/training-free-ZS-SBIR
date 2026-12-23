"""Magnitude versus assignment, paired decomposition at fixed conditional sketch."""
from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
sha=lambda path:sha256(path.read_bytes()).hexdigest()
f=np.load(d/'mass_energy.npz');s=np.load(d/'mass_swap.npz');y=s['y']
assert sha(d/'mass_energy-plan.md')=='2e78f33a027d887d13416d2784236d82e029d141fb16044f6f34c46799742d80'
assert f['code']==sha(p.with_name('mass_energy.py'))
for k in ['source','photo','sketch','evaluator']:assert f[k]==s[k]
np.testing.assert_array_equal(y,f['y'])
x=f['ap'].astype(float);assert x.shape==(2,14179,2) and np.isfinite(x).all()
print(f['gpu'],f['code'],sha(d/'mass_energy.npz'))
w=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000);n=np.bincount(y)
for j,metric in enumerate(['AP','P100']):
    G,C=s['ap'][1,:,:,j].astype(float);O,M=x[:,:,j];print(metric,'G order magnitude C',np.mean([G,O,M,C],1)*100)
    checks=[]
    for name,z in [('order at G',O-G),('order at C',C-M),('size at G',M-G),('size at C',C-O),('interaction',C-O-M+G),('size minus order',M-O),('mean size',.5*(M-G+C-O)),('mean order',.5*(O-G+C-M))]:
        t=np.bincount(y,z);lo,hi=np.quantile(100*(w@t)/(w@n),[.025,.975]);print('%s %+.6f [%+.6f,%+.6f] %d/25'%(name,100*z.mean(),lo,hi,sum(t>0)));checks.append(lo>0)
    print('order pass',all(checks[:2]),'magnitude pass',all(checks[2:4]))
