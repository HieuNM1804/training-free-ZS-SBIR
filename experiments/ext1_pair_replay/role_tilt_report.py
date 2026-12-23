from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return sha256(f.read_bytes()).hexdigest()
f=np.load(d/'role_tilt.npz');x=f['x'];a=f['a'];assert x.shape==(25,6,3) and a.shape==(25,10)
assert sha(d/'role_tilt-plan.md')=='fa0629f4190eefc8f1c22386864bca4d2f239eb1cac522f220554589ff473e8b'
for key,name in [('code','role_tilt'),('rm','refine_measure')]:assert f[key]==sha(p.with_name(name+'.py'))
print(f['gpu'],f['code'],sha(d/'role_tilt.npz'),f['words'])
np.testing.assert_allclose(x[:,4]+x[:,5]*.5,x[:,3],atol=1e-10,rtol=0)
r=np.load(d/'native_support.npz');y=r['g'][r['s']];n=np.bincount(y)
np.testing.assert_allclose(a[:,0]/n,1-np.bincount(y,np.load(d/'refine_measure.npz')['x'][:,0])/n,atol=1e-6,rtol=0)
W=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
def stat(tag,u,b):
 t=100*(W@u)/(W@b);assert np.isfinite(t).all();print(tag,round(t[0],5),np.round(np.quantile(t[1:],[.025,.975]),5))
print('mAP',100-100*a[:,0].sum()/n.sum(),'queries bracket',int(a[:,5].sum()))
for k,t in [(0,'source'),(2,'joint')]:stat(t+' coverage',x[:,k,0],np.ones(25))
stat('inversions %',a[:,1],a[:,0]);stat('brackets %',a[:,6],a[:,0])
for tag,u,b in [('source',x[:,1],x[:,0,0]),('joint',x[:,3],x[:,2,0]),('both',x[:,4],x[:,2,0]),('same',x[:,5],x[:,2,0]),('bracket',a[:,7:],a[:,5]),('inv',a[:,2:5],a[:,1])]:
 print(tag)
 for j,name in enumerate(['word','permutation','mean']):stat(name,u[:,j],b)
 stat('word-perm',u[:,0]-u[:,1],b);stat('word-mean',u[:,0]-u[:,2],b)
