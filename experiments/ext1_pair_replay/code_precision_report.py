"""Numerical audit of semantic probability decoding."""
from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return sha256(f.read_bytes()).hexdigest()
assert sha(d/'code_precision-plan.md')=='b6c30255c25966ff8b009671ae0b0985a3adf25c450bd48d2975bdf05d5030d0'
f=np.load(d/'code_precision.npz');u=np.load(d/'code_inverse.npz')
assert f['code']==sha(p.with_name('code_precision.py')) and f['ref']==sha(d/'native_support.npz')
assert f['nt']==u['nt'] and f['rm']==u['rm']
print(f['gpu'],f['code'],sha(d/'code_precision.npz'),'absolute dot of weakest directions',f['alignment'])
gates=[]
for k in ('q','g'):
    v=f[k];a=u[k+'e'][1]
    assert v.shape==(3,5) and np.isfinite(v).all()
    np.testing.assert_allclose(v[0,:2],[(a*a).mean(),a.max()],rtol=1.e-5,atol=1.e-12)
    np.testing.assert_allclose(f[k+'s'],u[k+'s'][1,:3],rtol=1.e-5)
    print(k,'RMS, max, fraction in weakest singular direction')
    for i,label in enumerate(('A','B','C')):
        print(label,'%.9g %.9g %.9f'%(v[i,0]**.5,v[i,1],v[i,2]))
    print('B/A MSE',v[1,0]/v[0,0]);gates.append(v[1,0]<.01*v[0,0])
print('pre-storage rounding dominates',all(gates))
