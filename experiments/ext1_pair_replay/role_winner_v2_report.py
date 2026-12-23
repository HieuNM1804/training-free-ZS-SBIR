from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return sha256(f.read_bytes()).hexdigest()
f=np.load(d/'role_winner_v2.npz');x=f['a'];n=f['n'];assert x.shape==(25,20) and np.isfinite(x).all() and x.min()>=-1e-10
assert f['code']==sha(p.with_name('role_winner_v2.py')) and f['err']<1e-6
assert sha(d/'role_winner-plan.md')=='2462bb0b8b5de9aa05b54611b626fbda788af62d4850f6eebfb6b0524ef30bba'
print(f['gpu'],f['code'],sha(d/'role_winner_v2.npz'),f['err'],f['near'])
c=np.load(d/'role_ceiling.npz')['x'];np.testing.assert_allclose(x[:,0]+c[:,0],n,atol=1e-9,rtol=0)
np.testing.assert_allclose(x[:,1:6].sum(1),x[:,0],atol=1e-9,rtol=0)
np.testing.assert_allclose(x[:,6:11].sum(1),c[:,1],atol=1e-9,rtol=0)
np.testing.assert_allclose(x[:,11:19:2].sum(1),x[:,2]+x[:,4]+x[:,5],atol=1e-9,rtol=0)
np.testing.assert_allclose(x[:,12:19:2].sum(1),x[:,3]+x[:,4]+x[:,5],atol=1e-9,rtol=0)
W=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
def stat(tag,u,b):
 t=100*(W@u)/(W@b);print(tag,round(t[0],5),np.round(np.quantile(t[1:],[.025,.975]),5))
for j,t in enumerate(['neither','positive','negative','different','same']):
 stat(t,x[:,j+1],x[:,0]);stat(t+' 00',x[:,j+6],c[:,1]);stat('cost',x[:,j+1],n)
for i in [11,12]:
 b=x[:,i:19:2].sum(1)
 for j,t in enumerate(['none','sketch','photo','both']):stat(str(i)+t,x[:,i+2*j],b)
stat('upper',x[:,19],n)
