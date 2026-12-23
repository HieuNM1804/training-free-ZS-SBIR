from pathlib import Path
import hashlib,numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(x):return hashlib.sha256(x.read_bytes()).hexdigest()
assert sha(d/'role_headspan-plan.md')=='253e89edfe1cc0baf08ab664366ad5fdcddd03f830d0fa3e76884df55eb4c0a5'
f=np.load(d/'role_headspan.npz');a=f['a'];r=np.load(d/'radial.npz');b=np.load(d/'role_carrier.npz')
for k,t in [('rad','radial'),('code','role_headspan'),('sec','role_secant')]:assert f[k]==sha(p.with_name(t+'.py'))
assert a.shape==(2,2,25,3) and np.isfinite(a).all() and max(f['err'])<1e-9
assert np.all(f['ids']==b['ids'][:2]) and np.all(f['ids']==[r['sketch'],r['photo']])
n=b['a'][0,1];assert np.allclose(a[:,1],n,atol=1e-8,rtol=0)
print(f['gpu'],f['code'],sha(d/'role_headspan.npz'),'err',max(f['err']))
w=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
print('AP P100 source | three CI95 | positive classes')

h=np.load(d/'role_orientation.npz');assert h['code']==sha(p.with_name('role_orientation.py')) and np.all(h['ids'][:2]==f['ids'])
stats=f['stats'];np.testing.assert_allclose(stats[:2],stats[2:]);print('energy photo sketch',stats[:2])
R=b['a'][0,0];ABG=h['a'][0,0];g,l=a[:,0]
G=.5*(g-ABG+R-l);L=.5*(l-ABG+R-g)
np.testing.assert_allclose(G+L,R-ABG,atol=1e-9,rtol=0)
z=r['a'][2].astype(float);z[:,2]/=np.bincount(r['src'])[r['src']];cr=np.zeros((25,3));np.add.at(cr,r['y'],z)
for k,x in [('common',g),('specific',l),('common-R',g-R),('specific-R',l-R),('common-CR',g-cr),('specific-CR',l-cr),('L1',G),('L2',L),('L2-L1',L-G),('L1-first',g-ABG),('L1-last',R-l),('L2-first',l-ABG),('L2-last',R-g),('interaction',R+ABG-g-l)]:
 v=100*(w@x)/(w@n);print(k,np.round(v[0],6),np.round(np.quantile(v[1:],[.025,.975],axis=0).T.flatten(),6),(x>0).sum(0))
