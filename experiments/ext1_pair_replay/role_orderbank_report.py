"""Split the order effect across the two image domains."""
from hashlib import sha256
from pathlib import Path
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(x):return sha256(x.read_bytes()).hexdigest()
f=np.load(d/'role_orderbank.npz');r=np.load(d/'role_spectrum.npz')
assert sha(d/'role_orderbank-plan.md')=='8cc1f503c0052c0150bbc2dc19b337b79b3991fa80c5e63bb181d0b727d0a152'
for k,v in [('code','role_orderbank'),('ang','role_angular'),('rm','refine_measure')]:assert f[k]==sha(p.with_name(v+'.py'))
for key in ['ref','ev','ck','n']:np.testing.assert_array_equal(f[key],r[key])
assert f['err']<1e-6
n=f['n'];assert n.sum()==14179 and f['sums'].shape==(8,25,4)
print(f['gpu'],sha(d/'role_orderbank.npz'),f['err'])
ref=np.load(d/'role_metricshift.npz')
z=np.load(d/'role_orderdomains.npz');np.testing.assert_array_equal(z['n'],n)
assert list(ref['tags'])==['B1','W0','product','U','h','z']
err=100*(f['sums'][[3,7]]-ref['sums'][[1,3]])/n[:,None]
print('max endpoint error per class',abs(err).max());assert abs(err).max()<.02
w=np.random.default_rng(42).multinomial(25,[.04]*25,5000)
def describe(name,t):
    lo,hi=np.quantile((w@t)/(w@n)[:,None],[.025,.975],axis=0)
    print(name,' '.join('%+.5f [%.5f, %.5f] %d'%z for z in zip(t.sum(0)/n.sum(),lo,hi,(t>0).sum(0))),'both',int((t>0).all(1).sum()))
parts=[]
for tag,v in zip(['W0','U','z'],[f['sums'][:4],f['sums'][4:],z['sums']]):
    X=100*v[:,:,[0,2]];a,b,c,h=X;print(tag,np.round(X.sum(1)/n.sum(),5))
    S=.5*(c-a+h-b);P=.5*(b-a+h-c);np.testing.assert_allclose(S+P,h-a,atol=1e-8)
    for name,t in [('sketch',S),('photo',P),('difference',S-P),('interaction',h+a-b-c)]:describe(name,t)
    parts.append((S,P,S-P))
for i,tag in enumerate(['W0','U']):
    for name,t,u in zip(['sketch','photo','difference'],parts[-1],parts[i]):describe('z-'+tag+' '+name,t-u)
