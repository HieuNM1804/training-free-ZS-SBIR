from pathlib import Path
import hashlib,numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(x):return hashlib.sha256(x.read_bytes()).hexdigest()
assert sha(d/'role_factor-plan.md')=='40d675739acee3af9f5f69268a6b95b0a1e2dc83014062c05306fba7509f9bf0'
f=np.load(d/'role_factor.npz');a=f['a'];r=np.load(d/'radial.npz');b=np.load(d/'role_carrier.npz')
for k,t in [('rad','radial'),('code','role_factor'),('sec','role_secant')]:assert f[k]==sha(p.with_name(t+'.py'))
assert a.shape==(3,2,25,3) and np.isfinite(a).all() and max(f['err'])<1e-9
assert np.all(f['ids']==b['ids'][:3]) and np.all(f['ids']==[r['sketch'],r['photo']])
n=b['a'][0,1];assert np.allclose(a[:,1],n,atol=1e-8,rtol=0)
print(f['gpu'],f['code'],sha(d/'role_factor.npz'),'err',max(f['err']))
w=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
print('AP P100 source | three CI95 | positive classes')

h=np.load(d/'role_orientation.npz');assert h['code']==sha(p.with_name('role_orientation.py')) and np.all(h['ids'][:3]==f['ids'])

ref=np.load(d/'role_headspan.npz');assert ref['code']==sha(p.with_name('role_headspan.py')) and np.all(ref['ids']==f['ids'][:2])
np.testing.assert_allclose(f['stats'][:,2],1)
print('projector cos2 and energy by photo sketch',f['stats'][:,:2])
R=b['a'][0,0];ABG=h['a'][0,0];C=ref['a'][0,0];t,c,u=a[:,0]
z=r['a'][2].astype(float);z[:,2]/=np.bincount(r['src'])[r['src']];cr=np.zeros((25,3));np.add.at(cr,r['y'],z)
rows=[('route-content',t-c),('route-den',t-u),('content-den',c-u)]
for k,x in [('route',t),('content',c),('den',u)]:
 rows += [(k,x),(k+'-ABG',x-ABG),(k+'-common',x-C),(k+'-R',x-R),(k+'-CR',x-cr)]
v=np.stack([100*(w@x)/(w@n) for k,x in rows]);dev=np.quantile(np.abs(v[:3,1:,0]-v[:3,0:1,0]).max(0),.95)
print('simultaneous AP radius',dev)
for (k,x),m in zip(rows,v):
 print(k,np.round(m[0],6),np.round(np.quantile(m[1:],[.025,.975],axis=0).T.flatten(),6),(x>0).sum(0))
