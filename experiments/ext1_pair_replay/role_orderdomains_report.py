"""Split the order effect across the two image domains."""
from hashlib import sha256
from pathlib import Path
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(x):return sha256(x.read_bytes()).hexdigest()
f=np.load(d/'role_orderdomains.npz');r=np.load(d/'role_spectrum.npz')
assert sha(d/'role_orderdomains-plan.md')=='d3c61351f78fc62470a2d62e842b72f6421f2e0ff9e5350e38c634ef55dcb8f5'
for k,v in [('code','role_orderdomains'),('ang','role_angular'),('rm','refine_measure')]:assert f[k]==sha(p.with_name(v+'.py'))
for key in ['ref','ev','ck','n']:np.testing.assert_array_equal(f[key],r[key])
assert f['err']<1e-6
n=f['n'];assert n.sum()==14179 and f['sums'].shape==(4,25,4)
print(f['gpu'],sha(d/'role_orderdomains.npz'),f['err'])
assert f['spec']==r['code']
np.testing.assert_allclose(f['sums'][[0,3]],r['sums'][[3,7]],atol=1e-6,rtol=0)
X=100*f['sums'][:,:,[0,2]];w=np.random.default_rng(42).multinomial(25,[.04]*25,5000)
print('all, @200',np.round(X.sum(1)/n.sum(),6))
a,b,c,h=X
S=.5*(c-a+h-b);P=.5*(b-a+h-c)
np.testing.assert_allclose(S+P,h-a,atol=1e-8)
for name,t in [('sketch',S),('photo',P),('difference',S-P),('interaction',h+a-b-c),('sketch first',c-a),('sketch last',h-b),('photo first',b-a),('photo last',h-c)]:
    lo,hi=np.quantile((w@t)/(w@n)[:,None],[.025,.975],axis=0)
    print(name,' '.join('%+.5f [%.5f, %.5f] %d'%z for z in zip(t.sum(0)/n.sum(),lo,hi,(t>0).sum(0))),'both',int((t>0).all(1).sum()),'min20',np.round(np.sort(t/n[:,None],axis=0)[:20].mean(0),4))
