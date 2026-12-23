from pathlib import Path
import numpy as np,hashlib
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(x):return hashlib.sha256(x.read_bytes()).hexdigest()
assert sha(d/'role_classmean-plan.md')=='dcc482f93348fe2664031c2888b591a509baad4e43a827d627d226ff4af08573'
f=np.load(d/'role_classmean.npz');a=f['a'];r=np.load(d/'role_radialaxis.npz')['a']
for k,t in [('rad','radial'),('code','role_classmean'),('sec','role_secant'),('pref','role_preference')]:assert f[k]==sha(p.with_name(t+'.py'))
assert a.shape==(5,2,25,3) and np.isfinite(a).all() and f['err']<1e-10
n=a[0,1];assert np.allclose(a[:,1],n,atol=1e-8,rtol=0)
np.testing.assert_allclose(a[[0,3]],r[[0,2]],atol=1e-8,rtol=0)
print(f['gpu'],f['code'],sha(d/'role_classmean.npz'),'err',f['err'])
w=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
print('AP P100 source | three CI95 | positive classes')
q,m,l,t,e=a[:,0];M=(m-q+t-l)/2;L=(l-q+t-m)/2
np.testing.assert_allclose(M+L,t-q,atol=1e-10,rtol=0)
for k,x in [('R',q),('all',m),('label',l),('other',t),('exclude',e),('all-R',m-q),('other-all',t-m),('label-R',l-q),('other-label',t-l),('exclude-all',e-m),('M',M),('L',L),('L-M',L-M)]:
 y=100*(w@x)/(w@n);print(k,np.round(y[0],6),np.round(np.quantile(y[1:],[.025,.975],axis=0).T.flatten(),6),(x>0).sum(0))
