from pathlib import Path
import numpy as np,hashlib
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(x):return hashlib.sha256(x.read_bytes()).hexdigest()
assert sha(d/'role_jensen-plan.md')=='7c277f695060c597627fe25a728cf8273e205630f79856484e0472f0782bcfb3'
f=np.load(d/'role_jensen.npz');a=f['a'];b=np.load(d/'role_link.npz')['a'][1,1]
for key,name in [('sec','role_secant'),('rm','refine_measure'),('code','role_jensen'),('link','role_link')]:assert f[key]==sha(p.with_name(name+'.py'))
assert a.shape==(6,2,25,3) and np.isfinite(a).all() and f['err']<.001 and min(f['low'])>0
np.testing.assert_allclose(a[4:],b,atol=1e-8,rtol=0)
n=b[0,1];assert np.allclose(a[:,1],n,atol=1e-8,rtol=0)
print(f['gpu'],f['code'],sha(d/'role_jensen.npz'),'error',f['err'],'min',f['low'])
w=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
def show(tag,z):
 y=100*(w@z)/(w@n);print(tag,np.round(y[0],5),np.round(np.quantile(y[1:],[.025,.975],axis=0).T.flatten(),5),(z>0).sum(0))
print('AP P100 source | three CI95 | positive classes')
M,A,B,K,L,Z=a[:,0];J=(A-M+K-B)/2;C=(B-M+K-A)/2
np.testing.assert_allclose(J+C,K-M,atol=1e-9,rtol=0)
for label,x in [('M',M),('M+J',A),('M-C',B),('K',K),('M-L',M-L),('K-Z',K-Z),('net',K-M),('J',J),('C',C),('C-J',C-J),('J1',A-M),('J2',K-B),('C1',B-M),('C2',K-A),('interaction',K+M-A-B)]:show(label,x)
