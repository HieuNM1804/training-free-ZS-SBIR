from pathlib import Path
import numpy as np,hashlib
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(x):return hashlib.sha256(x.read_bytes()).hexdigest()
assert sha(d/'role_costgap-plan.md')=='cb584a4e9d79a692ee5333fa7d55ba4a6b89a2e0adf424fb3dc09ad48b5eb9ed'
f=np.load(d/'role_costgap.npz');a=f['a'];b=np.load(d/'role_chain.npz')['a']
for key,name in [('rm','refine_measure'),('code','role_costgap')]:assert f[key]==sha(p.with_name(name+'.py'))
assert a.shape==(25,25,6) and np.isfinite(a).all() and f['err']<1e-9
np.testing.assert_allclose(a[:,:,0],5000-50*np.eye(25),atol=1e-7,rtol=0)
np.testing.assert_allclose(a[:,:,4]-a[:,:,5],a[:,:,3],atol=1e-6,rtol=0)
np.testing.assert_allclose(a[:,:,1],b[:,:,4],rtol=0,atol=1e-6)
print(f['gpu'],f['code'],sha(d/'role_costgap.npz'),'err',f['err'])
w=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
def show(k,y):print(k,round(y[0],8),np.round(np.quantile(y[1:],[.025,.975]),8))
for i,t in enumerate(['source','same','other']):show('cost '+t,w@f['cost'][:,i]/25)
for key in ['within','across']:
 if key=='within':v=w@a[np.arange(25),np.arange(25)]
 else:
  z=a.copy();z[np.arange(25),np.arange(25)]=0;v=np.einsum('bi,bj,ijd->bd',w,w,z)
 assert (v[:,0]>0).all();v=v[:,1:]/v[:,0:1]
 for i,t in enumerate(['V','t*u','G','original','new']):show(key+' '+t,v[:,i])
 show(key+' effect vs estimate',v[:,2]-v[:,0]);show(key+' nonlinear',v[:,2]-v[:,1])
