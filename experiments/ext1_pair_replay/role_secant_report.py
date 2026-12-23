from pathlib import Path
import hashlib,numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(x):return hashlib.sha256(x.read_bytes()).hexdigest()
assert sha(d/'role_secant-plan.md')=='2950ae40609d90204fe06968b1da4f42afbc12e870241166d74bd06ab5921255'
f=np.load(d/'role_secant.npz');r=np.load(d/'radial.npz');a=f['a']
assert a.shape==(3,2,25,3) and np.isfinite(a).all() and f['checks'][-1]<1e-8
assert f['code']==sha(p.with_name('role_secant.py')) and f['ph']==r['photo'] and f['sk']==r['sketch']
print(f['gpu'],f['code'],sha(d/'role_secant.npz'),'errors',f['checks'])
y=r['y'];s=r['src'];wt=1/np.bincount(s)[s];w=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
for i,tag in enumerate(['AP','P100','source']):
 q=wt if i==2 else np.ones(len(y));n=np.bincount(y,q);x=a[:,0,:,i]
 for j in range(3):np.testing.assert_allclose(n,a[j,1,:,i],atol=1e-8,rtol=0)
 ref=np.bincount(y,r['a'][3,:,i]*q);other=np.bincount(y,r['a'][2,:,i]*q)
 err=100*np.abs(x[0]-ref).sum()/n.sum();print(tag,'ref error',err,'R point secant',100*x.sum(1)/n.sum())
 if i<2:assert err<1e-4
 for key,val in [('secant-R',x[2]-x[0]),('secant-point',x[2]-x[1]),('secant-CR',x[2]-other)]:
  print(tag,key,round(100*val.sum()/n.sum(),6),np.round(np.quantile(100*(w@val)/(w@n),[.025,.975]),6),sum(val>0))
