from pathlib import Path
import numpy as np,hashlib
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(x):return hashlib.sha256(x.read_bytes()).hexdigest()
assert sha(d/'role_link-plan.md')=='b3d39c7f0c2ca8d4ebf7e41fdcc09bcfa4b6c15958996bb4799d97c17955a9af'
f=np.load(d/'role_link.npz');a=f['a'];r=np.load(d/'role_bridge.npz');b=r['a'][0]
for key,name in [('sec','role_secant'),('rm','refine_measure'),('code','role_link'),('ang','role_angular')]:assert f[key]==sha(p.with_name(name+'.py'))
assert f['ck']==r['ck'] and a.shape==(2,2,2,2,25,3) and np.isfinite(a).all()
np.testing.assert_allclose(a[:,1,1],b[0,[0,1],[0,1]],atol=1e-8,rtol=0)
n=b[0,0,0,1];assert np.allclose(a[:,:,:,1],n,atol=1e-8,rtol=0)
print(f['gpu'],f['code'],sha(d/'role_link.npz'),'errors',f['err'],'range',f['ranges'])
w=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
x=a[:,:,:,0];delta=x[1]-x[0];vis=b[1,1,1,0]-b[1,0,0,0]
def show(tag,z):
 y=100*(w@z)/(w@n);print(tag,np.round(y[0],5),np.round(np.quantile(y[1:],[.025,.975],axis=0).T.flatten(),5),(z>0).sum(0))
print('AP P100 source | three CI95 | positive classes')
for i,q in enumerate('LZ'):
 for j,g in enumerate('LZ'):
  t=q+g
  for k in range(2):show(t+str(k),x[k,i,j])
  show(t+' effect',delta[i,j]);show(t+' vs cos',delta[i,j]-vis)
  if i*j==0:
   show(t+' vs ZZ',delta[i,j]-delta[1,1]);show(t+' final gap',x[1,i,j]-x[1,1,1])
show('MLP interaction change',delta[0,0]+delta[1,1]-delta[0,1]-delta[1,0])
