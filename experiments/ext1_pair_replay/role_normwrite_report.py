from pathlib import Path
import numpy as np,hashlib
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(x):return hashlib.sha256(x.read_bytes()).hexdigest()
assert sha(d/'role_normwrite-plan.md')=='ecf8094ed58e82aea1af0641e64d62656049ed65732b2853e35482d00c28517e'
f=np.load(d/'role_normwrite.npz');a=f['a'];r=np.load(d/'role_bridge.npz')['a'][0]
for key,name in [('rm','refine_measure'),('code','role_normwrite'),('sec','role_secant')]:assert f[key]==sha(p.with_name(name+'.py'))
assert a.shape==(10,2,25,3) and np.isfinite(a).all() and f['err']<1e-5
n=a[0,1];assert np.allclose(a[:,1],n,atol=1e-8,rtol=0)
np.testing.assert_allclose(a[[1,8,2,9]],r[:,1].reshape(4,2,25,3),atol=1e-8,rtol=0)
print(f['gpu'],f['code'],sha(d/'role_normwrite.npz'),'err',f['err'],'norm ratio',f['ratio'])
w=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
def show(t,x):
 y=100*(w@x)/(w@n);print(t,np.round(y[0],5),np.round(np.quantile(y[1:],[.025,.975],axis=0).T.flatten(),5),(x>0).sum(0))
print('AP P100 source | three CI95 | positive classes')
show('cos rounding0',a[0,0]-a[2,0]);show('cos rounding1',a[7,0]-a[9,0])
for i,t in enumerate(['cos','z']):
 b,c,e,g=a[np.array([0,3,5,7])+i,0]
 dn=(c-b+g-e)/2;dy=(e-b+g-c)/2
 for k,x in [('00',b),('01',c),('10',e),('11',g),('change',g-b),('den-old',c-b),('den-new',g-e),('num-old',e-b),('num-new',g-c),('den',dn),('num',dy),('den-num',dn-dy),('interaction',g+b-e-c)]:show(t+' '+k,x)
