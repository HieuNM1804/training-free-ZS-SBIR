from pathlib import Path
import numpy as np,hashlib
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(x):return hashlib.sha256(x.read_bytes()).hexdigest()
assert sha(d/'role_partition-plan.md')=='ba4849d09bf48ce1912f6861be6178a77413afeb52e95feef1bbcf8ed2ef71ac'
f=np.load(d/'role_partition.npz');a=f['a'];r=np.load(d/'role_classmean.npz')['a']
for k,t in [('rad','radial'),('code','role_partition'),('sec','role_secant'),('pref','role_preference')]:assert f[k]==sha(p.with_name(t+'.py'))
assert a.shape==(4,2,25,3) and np.isfinite(a).all() and f['err']<1e-10
n=a[0,1];assert np.allclose(a[:,1],n,atol=1e-8,rtol=0)
np.testing.assert_allclose(a[[0,3]],r[[0,1]],atol=1e-8,rtol=0)
print(f['gpu'],f['code'],sha(d/'role_partition.npz'),'err',f['err'],'within fraction',f['frac'])
w=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
print('AP P100 source | three CI95 | positive classes')
q,b,h,t=a[:,0];B=(b-q+t-h)/2;H=(h-q+t-b)/2
np.testing.assert_allclose(B+H,t-q,atol=1e-10,rtol=0)
for k,x in [('R',q),('class',b),('item',h),('global',t),('item-first',h-q),('item-last',t-b),('B',B),('W',H),('W-B',H-B)]:
 y=100*(w@x)/(w@n);print(k,np.round(y[0],6),np.round(np.quantile(y[1:],[.025,.975],axis=0).T.flatten(),6),(x>0).sum(0))
