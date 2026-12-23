"""Verify both endpoints, then compare numerator and denominator by query class."""
from pathlib import Path
import numpy as np,hashlib
here=Path(__file__).resolve();d=here.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
assert sha(d/'norm_partition-plan.md')=='d4ce271b041245bb634448be4d9a8cce234e2169acfbcf5a3aaa0bbf23aeb1a1'
r=np.load(d/'norm_partition.npz');x=r['x'];t=np.load(d/'partition_ap.npz')['initial']
assert sha(here.with_name('norm_partition.py'))==r['code'] and r['err']<1e-6
assert np.array_equal(r['cache'],np.load(d/'quartet.npz')['cache'])
assert x.shape==(14179,8) and np.isfinite(x).all() and x.min()>=0 and x.max()<=1
print(sha(d/'norm_partition.npz'),r['gpu'],r['err'])
for i,j in [(0,0),(1,2)]:
    e=abs(x[:,i]-t[:,j]);print('error',i,e.max(),e.mean(),sum(e>1e-5));assert e.mean()<1e-5
z=np.load(d.parent/'ext1-visual-error-audit/results/zero.npz');y=z['class_id']
w=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000);n=np.bincount(y)
def show(k,v):
    h=np.bincount(y,weights=100*v);ci=np.quantile((w@h)/(w@n),[.025,.975]);loo=(h.sum()-h)/(n.sum()-n)
    print('%s %.6f [%.6f, %.6f] classes %d/25 omit-one [%.6f, %.6f]'%(k,100*v.mean(),*ci,sum(h>0),loo.min(),loo.max()))
a,b=x[:,:2].T;show('total',b-a)
for i in (2,4,6):
    N,A=x[:,i:i+2].T;print('numerator share of interaction',1-(i-2)/4)
    show('numerator',(A-a+b-N)/2);show('denominator',(N-a+b-A)/2);show('A-N',A-N)
