"""Descriptive class-cluster audit of fixed-target probes on Ext-1."""
from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(x):return sha256(x.read_bytes()).hexdigest()
f=np.load(d/'role_balancedwords.npz');r=np.load(d/'role_conditioned.npz')
assert sha(d/'role_balancedwords-plan.md')=='0b28903d3c08173af9b561f1dfb9480098890643ccd6093e85f3c1ec5932a344'
for k,v in [('code','role_balancedwords'),('rm','refine_measure')]:assert f[k]==sha(p.with_name(v+'.py'))
for k in ['ref','ids','n']:np.testing.assert_array_equal(f[k],r[k])
n=f['n'];N=n.sum();Y=100*f['sums'];assert N==14179 and Y.shape==(2,25,3,2)
assert (Y>=0).all() and (Y<=100*n[None,:,None,None]).all()
w=np.random.default_rng(42).multinomial(25,[.04]*25,5000)
def show(name,a,base=0):
    lo,hi=np.quantile((w@a)/(w@n)[:,None],[.025,.975],axis=0)
    print(name,' '.join('%.5f [%.5f,%.5f] %d'%z for z in zip(a.sum(0)/N,lo,hi,(a>base*n[:,None]).sum(0))),'min20',np.sort(a/n[:,None],axis=0)[:20].mean(0).round(5))
print(f['gpu'],sha(d/'role_balancedwords.npz'),'cross class | within class')

R=np.load(d/'role_substitute.npz');np.testing.assert_array_equal(f['sums'],R['sums'])
B=100*f['totals'];assert B.shape==(2,3,25,3,2)
# Per-class means under each choice of weighting, equal classes.
base=Y/n[None,:,None,None];M=B[:,:, :, :, :].copy();M[:,0]/=n[None,:,None,None];M[:,1:]/=100
assert (M>=0).all() and (M<=100.000001).all()
n=np.ones(25);N=25
for i,key in enumerate(['original','equal_negatives','equal_targets','both']):
    z=base if not i else M[:,i-1]
    print(key)
    delta=z[1,:,0]-z[0,:,0]
    show('photo-sketch',delta)
    if not i:ref=delta
    else:show('reduction',ref-delta)
    if i==3:
        for h,k in enumerate(['sketch','photo']):
            a,b,c=z[h].transpose(1,0,2)
            show(k+' expected',a,50);show(k+' best',b,50);show(k+' direct',c,50)
            show(k+' expected-best',a-b);show(k+' direct-expected',c-a)

# Post-hoc attribution. Target weight is fixed when changing the negatives.
def analyze_arms():
    original,opponents,targets,both=[x[:,: ,0,:] for x in [base,M[:,0],M[:,1],M[:,2]]]
    a=(original-opponents+targets-both)/2
    b=(original-targets+opponents-both)/2
    np.testing.assert_allclose(a+b,original-both,atol=1e-12)
    for k in range(2):
        show(('sketch','photo')[k]+' candidate loss',a[k])
        show(('sketch','photo')[k]+' anchor loss',b[k])
    show('gap loss from candidate population',a[1]-a[0]);show('gap loss from targets',b[1]-b[0])
    show('interaction in gap',2*((original[1]-original[0])-(opponents[1]-opponents[0])-a[1]+a[0]))
    raw=np.load(d/'native_support.npz');g=raw['g'];s=raw['s'];count=np.bincount(s,minlength=len(g));u=np.bincount(g);v=np.bincount(g[count>0]);assert (v==100).all()
    # Reconstruct means for non-source opponents by linearity, within class only.
    other=(u-v);assert other.min()>0
    E=((u-1)*targets[1,:,1]-(v-1)*both[1,:,1])/other
    assert (E>=0).all() and (E<=100).all()
    for name,values in [('photo non-source',E),('photo source',both[1,:,1]),('difference',E-both[1,:,1])]:
        limits=np.quantile(w@values/25,[.025,.975]); print(name,round(values.mean(),5),limits.round(5),int((values>(0 if name=='difference' else 50)).sum()))
analyze_arms()
