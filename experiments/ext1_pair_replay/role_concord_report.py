from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return sha256(f.read_bytes()).hexdigest()
f=np.load(d/'role_concord.npz');x=f['x'];assert x.shape==(25,3,12) and np.isfinite(x).all()
assert sha(d/'role_concord-plan.md')=='f9fe13c2c9a46f9f1e379dd203aefd1d9e4a949753308778d0ab9ec86863f728'
for k,t in [('code','role_concord'),('rm','refine_measure'),('nt','native_ties')]:assert f[k]==sha(p.with_name(t+'.py'))
assert f['ref']==sha(d/'native_support.npz')
print(f['gpu'],f['code'],sha(d/'role_concord.npz'))
np.testing.assert_allclose(x[:,:,0],np.load(d/'code_dominance.npz')['x'][:,:,0],atol=1e-12,rtol=0)
for start in (2,6):np.testing.assert_allclose(x[:,:,start:start+4].sum(-1),x[:,:,1],atol=1e-12,rtol=0)
ref=np.load(d/'role_preference.npz')['x'][6]
print('double vs float aggregate',100*(x.sum(1)[:,[1,10]].mean(0)-ref[:,[1,5]].mean(0)))
W=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
def stat(label,num,den):
    val=100*(W@num)/(W@den);assert np.isfinite(val).all()
    print(label,round(val[0],5),np.round(np.quantile(val[1:],[.025,.975]),5))
m,b,agree,op,ok,wrong,same,flip,recover,lose,win,win2=x[:,2].T
stat('group',m,np.ones_like(m));stat('both choose same',b,m)
for k,v in [('CLS same',agree),('CLS other',op),('CLS correct',ok),('CLS swapped',wrong),('drop same',same),('drop other',flip),('drop correct',recover),('drop swapped',lose),('correct minus swapped',recover-lose)]:stat(k,v,b)
stat('win',win,m);stat('after',win2,m);stat('difference',win2-win,m)
