from pathlib import Path
import numpy as np,hashlib
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(x):return hashlib.sha256(x.read_bytes()).hexdigest()
assert sha(d/'role_chain-plan.md')=='4cd855d2cf0321e1948afa109d605e3d0a7ce88ca6732fcfc6c126a29c5e807e'
f=np.load(d/'role_chain.npz');a=f['a'];b=np.load(d/'role_assignment.npz')['a']
for key,name in [('rm','refine_measure'),('code','role_chain')]:assert f[key]==sha(p.with_name(name+'.py'))
assert a.shape==(25,25,5) and np.isfinite(a).all() and f['err']<1e-9
np.testing.assert_allclose(a[:,:,0],5000-50*np.eye(25),atol=1e-7,rtol=0)
np.testing.assert_allclose(a[:,:,1],a[:,:,2:].sum(2),atol=1e-6,rtol=0)
e=np.max(abs((a[:,:,1]-b[:,:,9])/a[:,:,0]));print(f['gpu'],f['code'],sha(d/'role_chain.npz'),'err',f['err'],'reference error',e,'stats',f['stats']);assert e<.001
w=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
for key in ['within','across']:
 if key=='within':v=w@a[np.arange(25),np.arange(25)]
 else:
  z=a.copy();z[np.arange(25),np.arange(25)]=0;v=np.einsum('bi,bj,ijd->bd',w,w,z)
 assert (v[:,0]>0).all();v=v[:,1:]/v[:,0:1]
 def show(k,y):print(key,k,round(y[0],7),np.round(np.quantile(y[1:],[.025,.975]),7))
 for i,t in enumerate('JBUV'):
  show(t,v[:,i]);
  if i:show('rest-'+t,v[:,0]-v[:,i])
