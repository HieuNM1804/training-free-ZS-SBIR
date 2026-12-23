from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return sha256(f.read_bytes()).hexdigest()
f=np.load(d/'role_allpairs.npz');x=f['x'][:,0,1,0];assert x.shape==(25,16) and np.isfinite(x).all()
assert sha(d/'role_allpairs-plan.md')=='e6e4773490d9842335e40e08ed513f417371b7abb4091c71299dcff37df06f36'
for t,k in [('code','role_allpairs'),('win','role_winner_v2')]:assert f[t]==sha(p.with_name(k+'.py'))
print(f['gpu'],f['code'],sha(d/'role_allpairs.npz'))
w=np.load(d/'role_winner_v2.npz');np.testing.assert_allclose(x[:,:6],w['a'][:,:6],atol=1e-5,rtol=1e-6)
W=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
a=W@x;N=W@w['n'];assert np.min(a[:,4])>0
for name,i in [('different bank',6),('photo beats sketch',7),('sketch beats photo',8),('query favors truth',11),('photo favors truth',12),('query log',13),('photo log',14),('remainder',15),('sketch minus photo',-1)]:
 v=(a[:,i] if i!=-1 else a[:,8]-a[:,7]);z=v/a[:,4]*(1 if i>=13 else 100)
 print(name,round(z[0],6),np.round(np.quantile(z[1:],[.025,.975]),6),'cost or sum',round(100*v[0]/N[0],6))
print('net classes',int((x[:,8]>x[:,7]).sum()))
