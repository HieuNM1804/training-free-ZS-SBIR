from pathlib import Path
import hashlib,numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(x):return hashlib.sha256(x.read_bytes()).hexdigest()
f=np.load(d/'role_weightcheck.npz');a=f['x'];assert a.shape==(25,14) and a[:,0].sum()==14179
assert f['code']==sha(p.with_name('role_weightcheck.py')) and f['pr']==sha(p.with_name('role_preference.py'))
u=np.load(d/'role_crossangle.npz')['h'];v=np.load(d/'role_preference.npz')['x'][-1]
np.testing.assert_allclose(a[:,1]*a[:,0],u[:,12],atol=1e-8,rtol=0)
np.testing.assert_allclose(a[:,[10,11,12,8]],v[:,[0,1,2,5]],atol=1e-8,rtol=0)
print(f['gpu'],f['code'],sha(d/'role_weightcheck.npz'),'plan',sha(d/'role_weightcheck-plan.md'))
for k,i in [('raw',1),('shifted',7)]:
 print(k,'sketch',100*np.average(a[:,i],weights=a[:,0]),'source',100*a[:,i+1].mean(),'tie',100*np.average(a[:,i+2],weights=a[:,0]),'A B C',100*a[:,i+3:i+6].mean(0))
print('changed',int(a[:,-1].sum()),'of',14179*99)
