from pathlib import Path
import numpy as np,hashlib
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(x):return hashlib.sha256(x.read_bytes()).hexdigest()
assert sha(d/'role_constrain-plan.md')=='a680683e88f6c4be55ed44625b5dbc8356b99851786c57c6080667aa6f4859d2'
f=np.load(d/'role_constrain.npz');a=f['a'];z=np.load(d/'role_bridge.npz')['a'][0,0,1,1]
for key,name in [('rm','refine_measure'),('code','role_constrain'),('sec','role_secant')]:assert f[key]==sha(p.with_name(name+'.py'))
assert a.shape==(4,2,25,3) and np.isfinite(a).all() and max(f['err'])<.001
np.testing.assert_allclose(a[0],z,atol=1e-8,rtol=0);n=z[1];np.testing.assert_allclose(a[:,1],np.stack([n]*4),atol=1e-8,rtol=0)
print(f['gpu'],f['code'],sha(d/'role_constrain.npz'),'bounds',f['err'])
w=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
def show(tag,x):
 y=100*(w@x)/(w@n[:,0] if x.ndim==1 else w@n);print(tag,np.round(y[0],6),np.round(np.quantile(y[1:],[.025,.975],axis=0).T.flatten(),6),(x>0).sum(0))
 return np.min(np.quantile(y[1:],.025,axis=0))
q,l,r,t=a[:,0]
print('AP P100 source | three CI95 | positive classes')
for label,x in [('z',q),('mvp',r),('mvp-z',r-q),('log mvp-z',t-l)]:show(label,x)
b=np.load(d.parent/'fixed-prefix-routing/results/compare-sketchy_1.npz');g=b['class_id'];B=np.load(d/'native_support.npz')['B'][:,0]
np.testing.assert_equal(np.bincount(g),n[:,0])
for label,v in [('B1',B),('product',b['product'][:,0])]:show('mvp vs '+label,r[:,0]-np.bincount(g,v))
print('kill',bool(r[:,0].sum()<q[:,0].sum()))
