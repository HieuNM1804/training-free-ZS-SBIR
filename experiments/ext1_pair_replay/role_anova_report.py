from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return sha256(f.read_bytes()).hexdigest()
f=np.load(d/'role_anova.npz');x=f['x'];n=f['n'];assert x.shape==(3,25,3,2,2) and np.isfinite(x).all()
assert sha(d/'role_anova-plan.md')=='9c11715ef1dc19a0e37a5019251f8f382f43b0ca73039d23a5158a0706d3c591'
for k,t in [('code','role_anova'),('rm','refine_measure'),('nt','native_ties'),('pref','role_preference')]:assert f[k]==sha(p.with_name(t+'.py'))
print(f['gpu'],f['code'],sha(d/'role_anova.npz'))
print('max differences',f['errors']);assert max(f['errors'])<1e-6 and x.min()>-1e-8
r=np.load(d/'native_support.npz');y=r['g'][r['s']];np.testing.assert_array_equal(n,np.bincount(y))
W=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
def stat(tag,u,den):
 t=100*(W@u)/(W@den);print(tag,round(t[0],5),np.round(np.quantile(t[1:],[.025,.975]),5))
ref=[np.load(d/'refine_measure.npz')['x'],r['B'],np.load(d/'radial.npz')['a'][3]]
for a,tag,u in zip(x,['z','B1','R'],ref):
 c,b,w=a.sum((2,3)).T;total=c+b+w
 np.testing.assert_allclose(total/n,1-np.bincount(y,u[:,0])/n,atol=1e-6,rtol=0)
 print(tag,'mAP',round(100-100*total.sum()/n.sum(),6),'cost',np.round(a.sum(0)*100/n.sum(),5))
 for key,v in [('class',c),('source',b),('within',w)]:stat(key,v,n);stat(key+' %',v,total)
 stat('within - between',w-b,n)
for k,t in [(1,'B1'),(2,'R')]:
 diff=(x[k]-x[0]).sum((2,3));print('z relative to',t)
 for key,v in zip(['class','source','within'],diff.T):stat(key,v,n)
 stat('total',diff.sum(1),n)
