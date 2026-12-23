from pathlib import Path
import numpy as np,hashlib
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(x):return hashlib.sha256(x.read_bytes()).hexdigest()
assert sha(d/'role_radialaxis-plan.md')=='05cef95da3decccf6c7c78ce6b6e31086b8efc31c3190314aeb8081acaa4dc77'
f=np.load(d/'role_radialaxis.npz');a=f['a'];r=np.load(d/'radial.npz');b=np.load(d/'role_secant.npz')
for key,name in [('rad','radial'),('code','role_radialaxis'),('sec','role_secant'),('origin','role_origin')]:assert f[key]==sha(p.with_name(name+'.py'))
assert a.shape==(3,2,25,3) and np.isfinite(a).all() and f['err']<1e-5
n=a[0,1];assert np.allclose(a[:,1],n,atol=1e-8,rtol=0)
np.testing.assert_allclose(a[0],b['a'][0],atol=1e-8,rtol=0)
assert f['sk']==r['sketch'] and f['ph']==r['photo']
print(f['gpu'],f['code'],sha(d/'role_radialaxis.npz'),'err',f['err'])
w=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
v=w@f['corr']/25;print('corr',round(v[0],6),np.round(np.quantile(v[1:],[.025,.975]),6),np.round([min(f['corr']),max(f['corr'])],6))
print('AP P100 source | three CI95 | positive classes')
q,m,t=a[:,0];ref=r['a'][2].astype(float);ref[:,2]/=np.bincount(r['src'])[r['src']];cr=np.zeros((25,3));np.add.at(cr,r['y'],ref)
for k,x in [('R',q),('proj',m),('diag',t),('proj-R',m-q),('diag-R',t-q),('proj-CR',m-cr),('diag-CR',t-cr)]:
 y=100*(w@x)/(w@n);print(k,np.round(y[0],6),np.round(np.quantile(y[1:],[.025,.975],axis=0).T.flatten(),6),(x>0).sum(0))
