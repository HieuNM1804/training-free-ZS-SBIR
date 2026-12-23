from pathlib import Path
import hashlib,numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(x):return hashlib.sha256(x.read_bytes()).hexdigest()
assert sha(d/'role_crossangle-plan.md')=='c2edde58aab89e04f27127a5a7e54554e89dd9a2078e88db616808355e8152f4'
f=np.load(d/'role_crossangle.npz');a=f['h'];assert a.shape==(25,19) and np.isfinite(a).all()
for key,stem in [('code','role_crossangle'),('ang','role_angular')]:assert f[key]==sha(p.with_name(stem+'.py'))
r=np.load(d/'role_angular.npz');assert f['ref']==r['ap_hash'];assert (a[:,0]==r['a'][:,0]).all()
np.testing.assert_allclose(a[:,[1,2,10,11]],r['a'][:,4:8],atol=1e-8,rtol=0)
print(f['gpu'],f['code'],sha(d/'role_crossangle.npz'))
w=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
def show(tag,x):
 v=100*(w@x)/(w@a[:,0]);print(tag,round(v[0],5),np.round(np.quantile(v[1:],[.025,.975]),5),int((x>0).sum()))
for i,m in enumerate(['AP','P100','source']):
 x=a[:,1:13].reshape(25,4,3)[:,:,i];u,v,z,q=x.T
 for j,tag in enumerate('bb bq qb qq'.split()):
  show(m+' '+tag,x[:,j])
  if j<3:
   show(m+' '+tag+'-qq',x[:,j]-q)
   if i==0:
    np.testing.assert_allclose(x[:,j]-q,a[:,13+j]+a[:,16+j],atol=1e-8,rtol=0)
    show(tag+' oracle',a[:,13+j]);show(tag+' harm',a[:,16+j])
 for name,b in [('angle_b',z-u),('angle_q',q-v),('scale_b',v-u),('scale_q',q-z),('interaction',q+u-z-v)]:show(m+' '+name,b)
