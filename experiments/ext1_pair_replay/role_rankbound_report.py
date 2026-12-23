from pathlib import Path
import numpy as np,hashlib
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(x):return hashlib.sha256(x.read_bytes()).hexdigest()
assert sha(d/'role_rankbound-plan.md')=='2f7d4b93462dfa77b255f47434510f6d2c3a24bb79fa85ecf93d76bafc214338'
f=np.load(d/'role_rankbound.npz');a=f['a'];b=np.load(d/'role_constrain.npz')['a']
for key,name in [('rc','role_constrain'),('code','role_rankbound')]:assert f[key]==sha(p.with_name(name+'.py'))
assert a.shape==(25,26) and np.isfinite(a).all() and a[:,0].sum()==14179
np.testing.assert_allclose(a[:,0],b[0,1,:,0]);err=np.abs(a[:,1:3]-b[[0,2],0,:,0].T)/a[:,:1]
assert err.max()<1e-7,err.max()
for z in [a[:,6:10].sum(1),a[:,20:23].sum(1)-a[:,23:].sum(1)]:np.testing.assert_allclose(a[:,2]-a[:,1],z,atol=1e-8,rtol=0)
assert (np.diff(a[:,[1,3,4,5]],axis=1)>=-1e-8).all()
print(f['gpu'],f['code'],sha(d/'role_rankbound.npz'),'max err',err.max())
w=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
def show(t,x,n=a[:,0]):
 y=(w@x)/(w@n);print(t,round(y[0],8),np.round(np.quantile(y[1:],[.025,.975]),8))
for i,k in enumerate(['change','tie','actual cap','family cap']):show(k,100*(a[:,2+i]-a[:,1]))
for i in range(4):show('quartile'+str(i+1),100*a[:,6+i])
show('correct cost',a[:,10]);show('gap',a[:,17:20].sum(1))
for i,k in enumerate(['before','between','after']):
 show(k+' count',a[:,11+i]);show(k+' cost',a[:,14+i],a[:,11+i]);show(k+' margin',a[:,17+i]);show(k+' gain',100*a[:,20+i]);show(k+' harm',100*a[:,23+i]);show(k+' net',100*(a[:,20+i]-a[:,23+i]))
