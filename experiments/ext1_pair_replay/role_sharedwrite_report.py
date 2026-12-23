from pathlib import Path
import numpy as np, hashlib
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(x):return hashlib.sha256(x.read_bytes()).hexdigest()
assert sha(d/'role_sharedwrite-plan.md')=='7789838f603f1d2713b3d26d2152750cad5652871df6054892bdfce68313cd35'
f=np.load(d/'role_sharedwrite.npz');a=f['a'];r=np.load(d/'role_normwrite.npz')['a']
for key,name in [('nw','role_normwrite'),('code','role_sharedwrite'),('sec','role_secant'),('origin','role_origin')]:assert f[key]==sha(p.with_name(name+'.py'))
assert a.shape==(6,2,25,3) and np.isfinite(a).all() and f['err']<1e-5
n=a[0,1];assert np.allclose(a[:,1],n,atol=1e-8,rtol=0)
np.testing.assert_allclose(a[:2],r[[0,7]],atol=1e-8,rtol=0)
print(f['gpu'],f['code'],sha(d/'role_sharedwrite.npz'),'err',f['err'])
w=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
def show(t,x):
 y=100*(w@x)/(w@n);print(t,np.round(y[0],5),np.round(np.quantile(y[1:],[.025,.975],axis=0).T.flatten(),5),(x>0).sum(0))
for t in ['corr','norm']:
 v=w@f[t]/25;print(t,round(v[0],6),np.round(np.quantile(v[1:],[.025,.975]),6),np.round([min(f[t]),max(f[t])],6))
print('AP P100 source | three CI95 | positive classes')
u,v=a[:2,0];show('before',u);show('after',v)
for k,t in [(2,'other'),(4,'CLS')]:
 b,c=a[k:k+2,0];B=(b-u+v-c)/2;C=(c-u+v-b)/2
 np.testing.assert_allclose(B+C,v-u,rtol=0,atol=1e-9)
 for tag,z in [('B-only',b),('C-only',c),('first',b-u),('last',v-c),('B',B),('C',C),('B-C',B-C)]:show(t+' '+tag,z)
