from pathlib import Path
import hashlib,numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(x):return hashlib.sha256(x.read_bytes()).hexdigest()
assert sha(d/'role_mixed-plan.md')=='b2662c0b641848f259a47c16ae565d27dfc96c1d35b60fc45591c9a0f78184fe'
f=np.load(d/'role_mixed.npz');a=f['a'];r=np.load(d/'radial.npz');b=np.load(d/'role_carrier.npz')
for k,t in [('rad','radial'),('code','role_mixed'),('sec','role_secant')]:assert f[k]==sha(p.with_name(t+'.py'))
assert a.shape==(3,2,25,3) and np.isfinite(a).all() and max(f['err'])<1e-9
assert np.all(f['ids']==b['ids']) and np.all(f['ids']==[r['sketch'],r['photo']])
n=b['a'][0,1];assert np.allclose(a[:,1],n,atol=1e-8,rtol=0)
print(f['gpu'],f['code'],sha(d/'role_mixed.npz'),'err',max(f['err']))
w=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
print('AP P100 source | three CI95 | positive classes')
R,D=b['a'][[0,4],0];A,H,K=a[:,0];B=(H-A+R-K)/2;X=(K-A+R-H)/2;den=A-D
z=r['a'][2].astype(float);z[:,2]/=np.bincount(r['src'])[r['src']];cr=np.zeros((25,3));np.add.at(cr,r['y'],z)
np.testing.assert_allclose(R-D,B+X+den,atol=1e-9,rtol=0)
for k,x in [('A',A),('AB',H),('AX',K),('A-R',A-R),('AB-R',H-R),('AX-R',K-R),('A-CR',A-cr),('AB-CR',H-cr),('AX-CR',K-cr),('den',den),('B',B),('X',X),('X-B',X-B),('X-den',X-den),('X-first',K-A),('X-last',R-H),('interaction',R+A-H-K)]:
 v=100*(w@x)/(w@n);print(k,np.round(v[0],6),np.round(np.quantile(v[1:],[.025,.975],axis=0).T.flatten(),6),(x>0).sum(0))
