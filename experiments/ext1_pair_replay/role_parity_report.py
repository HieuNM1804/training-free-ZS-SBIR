"""Class bootstrap of parity interventions on the fixed gallery."""
from pathlib import Path
import numpy as np,hashlib
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
assert sha(d/'role_parity-plan.md')=='e5fbea73af91d4132f0e0ee1458623583d390a59ef4ba331ea4ce9df27168910'
f=np.load(d/'role_parity.npz');b=np.load(d/'role_bridge.npz');r=np.load(d/'role_survival.npz');a=f['a']
assert f['code']==sha(p.with_name('role_parity.py')) and f['ref']==sha(d/'native_support.npz') and f['ck']==b['ck'] and f['rm']==r['rm'] and f['ev']==r['ev']
assert f['err']<1e-6 and a.shape==(2,7,25,3) and np.isfinite(a).all() and max(f['stats'][:,0])<1e-4
n=np.stack([r['n'],r['n'],np.full(25,100)],1)
err=[abs(a[1,3,:,:2]-r['sums'][0][:,[0,2]]).max()]
for i in range(2):
 for j in range(2):err.append(abs(a[i,j*3][:,[0,2]]-b['a'][0,1-i,j,j,0][:,[0,2]]).max())
print(f['gpu'],sha(d/'role_parity.npz'),f['err'],f['stats'],err);assert max(err)<.001
w=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
print('AP AP200 source')
for tag,R in zip(('cos','z'),a):
 print(tag,np.round(R.sum(1)*100/n.sum(0),5))
 for k,i in [('zero',0),('exchange',4)]:
  o,b,c=R[i:i+3];y=R[3]
  for key,x in [('E last',y-b),('E first',c-o),('O last',y-c),('O first',b-o),('both',y-o),('interaction',y+o-b-c)]:
   v=100*(w@x)/(w@n);parts=np.vstack([v[0],np.quantile(v[1:],[.025,.975],axis=0)]).T
   print(tag,k,key,' '.join('%.4f [%.4f,%.4f]'%tuple(t) for t in parts),(x>0).sum(0))
