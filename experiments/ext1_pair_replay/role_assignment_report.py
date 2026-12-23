from pathlib import Path
import numpy as np,hashlib
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(x):return hashlib.sha256(x.read_bytes()).hexdigest()
assert sha(d/'role_assignment-plan.md')=='365cd649e37855b0b7ef113d187055805d41683472d066b1bb755372e1f83217'
f=np.load(d/'role_assignment.npz');a=f['a']
for key,name in [('rm','refine_measure'),('code','role_assignment')]:assert f[key]==sha(p.with_name(name+'.py'))
assert a.shape==(25,25,10) and np.isfinite(a).all() and f['err']<1e-9
np.testing.assert_allclose(a[:,:,0],5000-50*np.eye(25),atol=1e-7,rtol=0)
np.testing.assert_allclose(a[:,:,8]-a[:,:,7],a[:,:,9],atol=1e-6,rtol=0)
print(f['gpu'],f['code'],sha(d/'role_assignment.npz'),'max error',f['err'])
w=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
for key in ['within','across']:
 if key=='within':v=w@a[np.arange(25),np.arange(25)]
 else:
  z=a.copy();z[np.arange(25),np.arange(25)]=0;v=np.einsum('bi,bj,ijd->bd',w,w,z)
 assert (v[:,0]>0).all();v=v[:,1:]/v[:,0:1];v[:,:6]*=100
 def show(k,y):print(key,k,round(y[0],6),np.round(np.quantile(y[1:],[.025,.975]),6))
 for i,t in enumerate(['single M','single logK','single J','pair M','pair logK','pair J','margin M','margin logK','margin J']):show(t,v[:,i])
 for i,t in [(0,'single'),(3,'pair')]:show('delta '+t,v[:,i+1]-v[:,i])
