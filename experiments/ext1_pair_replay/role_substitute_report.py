"""Descriptive class-cluster audit of fixed-target probes on Ext-1."""
from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(x):return sha256(x.read_bytes()).hexdigest()
f=np.load(d/'role_substitute.npz');r=np.load(d/'role_conditioned.npz')
assert sha(d/'role_substitute-plan.md')=='ec90f1c95fa7983966c7f7bbbf9a685dceb1f708b65511a28a35a8a198ab946a'
for k,v in [('code','role_substitute'),('rm','refine_measure')]:assert f[k]==sha(p.with_name(v+'.py'))
for k in ['ref','ids','n']:np.testing.assert_array_equal(f[k],r[k])
n=f['n'];N=n.sum();Y=100*f['sums'];assert N==14179 and Y.shape==(2,25,3,2)
assert (Y>=0).all() and (Y<=100*n[None,:,None,None]).all()
w=np.random.default_rng(42).multinomial(25,[.04]*25,5000)
def show(name,a,base=0):
    lo,hi=np.quantile((w@a)/(w@n)[:,None],[.025,.975],axis=0)
    print(name,' '.join('%.5f [%.5f,%.5f] %d'%z for z in zip(a.sum(0)/N,lo,hi,(a>base*n[:,None]).sum(0))),'min20',np.sort(a/n[:,None],axis=0)[:20].mean(0).round(5))
print(f['gpu'],sha(d/'role_substitute.npz'),'cross class | within class')
for k,v in zip(['sketch candidates','photo candidates'],Y):
    print(k);a,b,c=v.transpose(1,0,2)
    for h,x in [('expected',a),('first',b),('direct',c)]:show(h,x,50)
    show('expected-first',a-b);show('direct-expected',c-a)
show('sketch-photo expected',Y[0,:,0]-Y[1,:,0])
