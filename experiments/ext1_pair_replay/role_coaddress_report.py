from pathlib import Path
import numpy as np,hashlib
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(x):return hashlib.sha256(x.read_bytes()).hexdigest()
assert sha(d/'role_coaddress-plan.md')=='7a363c091981fa53f4edd3db9ba7a210a5178393bf541fb12bc177a55faeca48'
f=np.load(d/'role_coaddress.npz');a=f['a'];r=np.load(d/'radial.npz');b=np.load(d/'role_classmean.npz')
for k,t in [('rad','radial'),('code','role_coaddress'),('sec','role_secant')]:assert f[k]==sha(p.with_name(t+'.py'))
assert a.shape==(6,2,25,3) and np.isfinite(a).all() and max(f['err'])<1e-9
n=a[0,1];assert np.allclose(a[:,1],n,atol=1e-8,rtol=0)
print(f['gpu'],f['code'],sha(d/'role_coaddress.npz'),'err',f['err'],'repeat max',abs(a[:2]-b['a'][:2]).max())
np.testing.assert_allclose(a[:2],b['a'][:2],atol=1e-7,rtol=0)
w=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
print('AP P100 source | three CI95 | positive classes')
q,t,u,l,c,h=a[:,0];ref=r['a'][2].astype(float);ref[:,2]/=np.bincount(r['src'])[r['src']];cr=np.zeros((25,3));np.add.at(cr,r['y'],ref)
for k,x in [('R',q),('N',u),('C',c),('N-R',u-q),('C-R',c-q),('C-N',c-u),('C-CR',c-cr),('biasR',t-q),('biasN',l-u),('biasC',h-c),('halfR-C',.5*(t-q)-(h-c)),('halfN-C',.5*(l-u)-(h-c))]:
 y=100*(w@x)/(w@n);print(k,np.round(y[0],6),np.round(np.quantile(y[1:],[.025,.975],axis=0).T.flatten(),6),(x>0).sum(0))
m=f['mom'];assert m.shape==(25,4,4) and m[:,0,0].sum()==17100
def cov(x):return x[:,1:,1:]-x[:,1:,0:1]*x[:,0:1,1:]/x[:,0:1,0:1]
for key,z in [('all',cov(np.einsum('gi,ijk->gjk',w,m))),('within',np.einsum('gi,ijk->gjk',w,cov(m)))]:
 v=z[:,0,1:]/np.sqrt(z[:,0,0,None]*np.diagonal(z,axis1=1,axis2=2)[:,1:]);v=np.column_stack([v,v[:,0]-v[:,1]])
 print(key,'N C N-C',v[0],np.quantile(v[1:],[.025,.975],axis=0))
