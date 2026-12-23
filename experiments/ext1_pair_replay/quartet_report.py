"""Dyadic cluster bootstrap for matched four-source ranking contrasts."""
from pathlib import Path
import hashlib
import numpy as np

here=Path(__file__).resolve()
d=here.parents[2]/'docs/results/ext1-pair-replay'
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
assert sha(d/'quartet-plan.md')=='b06aeb1522a649e800084232e505165355ecb7366189cd97762fac74046c143d'
r=np.load(d/'quartet.npz'); x=r['out']
assert x.shape==(2,4,11,600) and np.isfinite(x).all() and r['err']<1e-5
assert sha(here.with_name('quartet.py'))==r['code'] and sha(here.with_name('ref_bilinear.py'))==r['bl']
assert np.array_equal(np.load(d/'role.npz')['cache'],r['cache']) and list(r['seeds'])==[42,43]
assert np.allclose(x[:,:,0],x[:,:,3]+x[:,:,5]+x[:,:,10]/2)
assert np.allclose(x[:,:,1],x[:,:,4]+x[:,:,6]+x[:,:,10]/2)
I,J=np.where(~np.eye(25,dtype=bool))
W=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
A=W[:,I].astype(float);B=A*W[:,J];A/=A.sum(1,keepdims=True);B/=B.sum(1,keepdims=True)
def report(key,v):
    t=v.mean(0)*100
    print(key, '%.6f [%.6f, %.6f] anchor [%.6f, %.6f] seeds %.6f %.6f' % (t.mean(),*np.quantile(B@t,[.025,.975]),*np.quantile(A@t,[.025,.975]),*(v.mean(1)*100)))
print('sha',sha(d/'quartet.npz'),r['gpu'],r['err'])
for name,z in zip(('GG','XG','GX','XX'),x.transpose(1,0,2,3)):
    print(name,'row col assignment K |C| |R| ties',np.round(100*z.mean((0,2))[[0,1,2,7,8,9,10]],6))
for v in [0,2,3]:
    print('XG compared to',('GG','XG','GX','XX')[v]);delta=x[:,1]-x[:,v]
    for idx,n in enumerate(('row','col','assignment','row_pos','col_pos','row_neg','col_neg','K','absC','absR')):report(n,delta[:,idx])
    report('domain',(delta[:,0]+delta[:,1])/2)
    report('role',(delta[:,0]-delta[:,1])/2)
