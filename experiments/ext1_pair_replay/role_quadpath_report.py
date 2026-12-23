from pathlib import Path
import hashlib,numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
assert sha(d/'role_quadpath-plan.md')=='1f5c0bff1ba4cb6d5abbd936ac390e2095c533247fc952d958be9adb216b66c8'
f=np.load(d/'role_quadpath.npz');a=f['a'];r=np.load(d/'role_biflip_loo.npz')
assert f['code']==sha(p.with_name('role_quadpath.py')) and f['rm']==sha(p.with_name('refine_measure.py'))
assert a.shape==(26,2,18) and f['er']<.0002 and np.all(a[:,0,5]==0)
np.testing.assert_allclose(a[:,:,:6],a[:,:,[0]]-a[:,:,6:12]+a[:,:,12:],atol=1e-12,rtol=0)
u=np.vstack([np.ones(25),1-np.eye(25)]);bound=100*np.einsum('ki,kj,ij->k',u,u,r['R'][:,:,3])/(u@r['counts'])
assert abs(f['total']-r['R'][:,:,3].sum())<.0002
print(f['gpu'],f['code'],sha(d/'role_quadpath.npz'),f['er'])
def show(k,x):print(k,np.round([x[0],min(x[1:]),max(x[1:])],6))
for t,z in zip(['errors','matched'],a.transpose(1,0,2)*100):
 print(t,'full min max after deleting one class')
 for j,k in enumerate(['CLS','prior','sketch','photo','joint','log z']):
  for b,l in enumerate(['ok','lost','fixed']):show(k+' '+l,z[:,j+6*b])
 c,v,s,g,w=z[:,:5].T
 show('loss sketch',.5*(v-s+g-w));show('loss photo',.5*(v-g+s-w));show('loss sketch minus photo',g-s)
 show('interaction',w+v-s-g)
 if t=='errors':show('CLS positive mass',c*bound/100)
show('loss difference vs control',100*((a[:,0,3]-a[:,0,2])-(a[:,1,3]-a[:,1,2])))
