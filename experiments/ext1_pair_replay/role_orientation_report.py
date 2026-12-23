from pathlib import Path
import hashlib,numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(x):return hashlib.sha256(x.read_bytes()).hexdigest()
assert sha(d/'role_orientation-plan.md')=='6e64454003fd146e72096b7c3c808c96248a4528295de68fda15597125ff199e'
f=np.load(d/'role_orientation.npz');a=f['a'];r=np.load(d/'radial.npz');b=np.load(d/'role_carrier.npz')
for k,t in [('rad','radial'),('code','role_orientation'),('sec','role_secant'),('origin','role_origin')]:assert f[k]==sha(p.with_name(t+'.py'))
assert a.shape==(3,2,25,3) and np.isfinite(a).all() and max(f['err'])<1e-9
assert np.all(f['ids']==b['ids']) and np.all(f['ids']==[r['sketch'],r['photo']])
n=b['a'][0,1];assert np.allclose(a[:,1],n,atol=1e-8,rtol=0)
print(f['gpu'],f['code'],sha(d/'role_orientation.npz'),'err',max(f['err']))
w=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
print('AP P100 source | three CI95 | positive classes')
h=np.load(d/'role_mixed.npz');assert h['code']==sha(p.with_name('role_mixed.py')) and np.all(h['ids']==f['ids'])
R=b['a'][0,0];AB=h['a'][1,0];g,l,F=a[:,0]
G=.5*(g-AB+R-l);L=.5*(l-AB+R-g)
np.testing.assert_allclose(G+L,R-AB,atol=1e-9,rtol=0)
z=r['a'][2].astype(float);z[:,2]/=np.bincount(r['src'])[r['src']];cr=np.zeros((25,3));np.add.at(cr,r['y'],z)
for k,x in [('ABG',g),('ABL',l),('ABLF',F),('G-R',g-R),('L-R',l-R),('R-F',R-F),('G-CR',g-cr),('L-CR',l-cr),('F-CR',F-cr),('G',G),('L',L),('G-L',G-L),('G-first',g-AB),('G-last',R-l),('L-first',l-AB),('L-last',R-g),('interaction',R+AB-g-l),('F-ABL',F-l)]:
 v=100*(w@x)/(w@n);print(k,np.round(v[0],6),np.round(np.quantile(v[1:],[.025,.975],axis=0).T.flatten(),6),(x>0).sum(0))
