from pathlib import Path
import hashlib,numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(x):return hashlib.sha256(x.read_bytes()).hexdigest()
assert sha(d/'role_angular-plan.md')=='bf4c33ef8b2a55758f99c491882cd4b8dee274a6083f6f9611113b4ffc67d000'
f=np.load(d/'role_angular.npz');a=f['a'];assert a.shape==(25,44) and np.isfinite(a).all()
for key,stem in [('code','role_angular'),('rm','refine_measure')]:assert f[key]==sha(p.with_name(stem+'.py'))
r=np.load(d/'refine_measure.npz')['x'][:,:2];assert hashlib.sha256(r.astype('<f8').tobytes()).hexdigest()==f['ap_hash']
assert np.all(a.sum(0)[:2]==[14179,14178]);np.testing.assert_allclose(a.sum(0)[6:8],r.sum(0),atol=1e-8,rtol=0)
print(f['gpu'],f['code'],sha(d/'role_angular.npz'),'err',f['err'])
w=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
def show(tag,x,n=0):
 v=(w@x)/(w@a[:,n]);print(tag,round(v[0],5),np.round(np.quantile(v[1:],[.025,.975]),5),int((x>0).sum()))
for j,k in enumerate('hbq'):
 for i,name in enumerate(['AP','P100']):show(k+' '+name,a[:,2+2*j+i]*100)
 if j<2:
  x=a[:,2+2*j]-a[:,6];np.testing.assert_allclose(x,a[:,8+j]+a[:,10+j],atol=1e-8,rtol=0)
  show(k+'-q',x*100);show(k+' oracle',100*a[:,8+j]);show(k+' harm',100*a[:,10+j]);show(k+' won %',100*a[:,12+j])
b=a[:,14:].reshape(25,2,3,5);np.testing.assert_allclose(b[:,:,0]+b[:,:,1],b[:,:,2],atol=1e-7,rtol=0)
for i,stage in enumerate(['attention','mlp']):
 for j,section in enumerate(['scale','angle','total']):
  for k,target in enumerate('peer other source same outside'.split()):show(stage+' '+section+' '+target,b[:,i,j,k],1)
  show(stage+' '+section+' same-outside',b[:,i,j,3]-b[:,i,j,4],1)
