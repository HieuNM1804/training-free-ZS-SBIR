from pathlib import Path
import numpy as np,hashlib
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(x):return hashlib.sha256(x.read_bytes()).hexdigest()
assert sha(d/'role_carrier-plan.md')=='94b9c5cda2270627f776ab77c8fc366bc517049383c7b358b4c143366c725d9c'
f=np.load(d/'role_carrier.npz');a=f['a'];r=np.load(d/'radial.npz');b=np.load(d/'role_classmean.npz')
for k,t in [('rad','radial'),('code','role_carrier'),('co','role_coaddress')]:assert f[k]==sha(p.with_name(t+'.py'))
assert a.shape==(6,2,25,3) and np.isfinite(a).all() and max(f['err'])<1e-9
n=a[0,1];assert np.allclose(a[:,1],n,atol=1e-8,rtol=0)
print(f['gpu'],f['code'],sha(d/'role_carrier.npz'),'err',f['err'],'repeat max',abs(a[:2]-b['a'][:2]).max())
np.testing.assert_allclose(a[:2],b['a'][:2],atol=1e-7,rtol=0)
w=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
print('AP P100 source | three CI95 | positive classes')
q,t,u,l,c,h=a[:,0];ref=r['a'][2].astype(float);ref[:,2]/=np.bincount(r['src'])[r['src']];cr=np.zeros((25,3));np.add.at(cr,r['y'],ref)
assert np.all(f['ids']==np.array([r['sketch'],r['photo']]))
e=f['energy'];assert e.shape==(4,3) and np.all(np.isfinite(e))
np.testing.assert_allclose(e.sum(1),1,atol=1e-10,rtol=0);np.testing.assert_allclose(e[:2],e[2:],atol=1e-10,rtol=0)
print('U D 2UD energy photo sketch',np.round(e[:2],6))
for k,x in [('R',q),('U',u),('D',c),('U-R',u-q),('D-R',c-q),('D-U',c-u),('U-CR',u-cr),('D-CR',c-cr),('biasR',t-q),('biasU',l-u),('biasD',h-c),('halfR-D',.5*(t-q)-(h-c)),('biasU-D',(l-u)-(h-c))]:
 y=100*(w@x)/(w@n);print(k,np.round(y[0],6),np.round(np.quantile(y[1:],[.025,.975],axis=0).T.flatten(),6),(x>0).sum(0))
