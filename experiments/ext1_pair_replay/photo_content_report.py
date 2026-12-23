"""Attribute within-class numerator to uniform read and selective attention."""
from pathlib import Path
import numpy as np,hashlib
here=Path(__file__).resolve();d=here.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
assert sha(d/'photo_content-plan.md')=='4168d50674ea4b810dab6d1fc752c31e4a3a560cc6591851659826f5e40d9723'
assert sha(d/'norm_partition.npz')=='2ce00f111d6b3e62a12487c615d44b7bda67bdf49dae93a58effba656bc60608'
r=np.load(d/'photo_content.npz');x=r['x'];p=np.load(d/'norm_partition.npz')
assert sha(here.with_name('photo_content.py'))==r['code'] and r['err']<1e-6
assert np.array_equal(r['cache'],p['cache'])
assert x.shape==(14179,4) and np.isfinite(x).all() and x.min()>=0 and x.max()<=1
print(sha(d/'photo_content.npz'),r['gpu'],r['err'])
z=np.load(d.parent/'ext1-visual-error-audit/results/zero.npz');y=z['class_id']
w=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000);n=np.bincount(y)
def show(k,v):
    h=np.bincount(y,weights=100*v);ci=np.quantile((w@h)/(w@n),[.025,.975]);loo=(h.sum()-h)/(n.sum()-n)
    print('%s %.6f [%.6f, %.6f] classes %d/25 omit-one [%.6f, %.6f]'%(k,100*v.mean(),*ci,sum(h>0),loo.min(),loo.max()))
a,b,N,A=p['x'][:,[0,1,4,5]].T
u,v,h,k=x.T;terms=[]
for label,start,end,m,s in [('no N',a,A,u,h),('after N',N,b,v,k)]:
    print(label);c=(m-start+end-s)/2;e=(s-start+end-m)/2;terms.append([c,e]);show('uniform',c);show('selective',e);show('U-V',c-e)
c,e=np.mean(terms,axis=0);print('mean');show('uniform',c);show('selective',e);show('U-V',c-e);show('sum',c+e)
assert np.abs(c+e-(A-a+b-N)/2).max()<1e-10
