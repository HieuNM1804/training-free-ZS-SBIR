from pathlib import Path
import numpy as np,hashlib
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(x):return hashlib.sha256(x.read_bytes()).hexdigest()
assert sha(d/'role_bridge-plan.md')=='05f460d424189bb5c1070aceb72d66db45216f8f278b27115edf07929ee2bfa6'
f=np.load(d/'role_bridge.npz');a=f['a'];r=np.load(d/'role_secant.npz');h=np.load(d/'role_angular.npz')['a']
for key,name in [('sec','role_secant'),('rm','refine_measure'),('code','role_bridge')]:assert f[key]==sha(p.with_name(name+'.py'))
assert f['ck']==r['ck'] and a.shape==(3,2,2,2,2,25,3) and np.isfinite(a).all()
np.testing.assert_allclose(a[0,0,:,1,0,:,:2],h[:,4:8].reshape(25,2,2).transpose(1,0,2),atol=1e-8,rtol=0)
n=r['a'][0,1];assert np.allclose(a[:,:,:,:,1],n,atol=1e-8,rtol=0)
print(f['gpu'],f['code'],sha(d/'role_bridge.npz'))
w=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
x=a[:,:,:,:,0];v=r['a'][2,0]-r['a'][0,0]
def show(tag,z):
 y=100*(w@z)/(w@n);print(tag,np.round(y[0],5),np.round(np.quantile(y[1:],[.025,.975],axis=0).T.flatten(),5),(z>0).sum(0))
print('AP P100 source | three CI95 | positive classes')
for i,name in enumerate('NHD'):
 for j,kind in enumerate(['z','cos']):
  b,c=x[i,j,0];e,g=x[i,j,1];t=name+kind
  for tag,z in [('00',b),('01',c),('10',e),('11',g),('both',g-b),('sketch',g-c),('photo',g-e),('interaction',b+g-c-e)]:show(t+' '+tag,z)
for j,kind in enumerate(['z','cos']):
 N,H,D=x[:,j,1,1]-x[:,j,0,0]
 for tag,z in [('H-D',H-D),('N-H',N-H),('D-R',D-v)]:show(kind+' '+tag,z)
show('R',v)
