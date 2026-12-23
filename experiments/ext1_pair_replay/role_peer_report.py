"""Compare redraw controls against exact mass of the orders that triggered the analysis."""
from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return sha256(f.read_bytes()).hexdigest()
assert sha(d/'role_peer-plan.md')=='d36d6a3cc9e27eacdc12fd988876e8570a6e035ff4e836ca52905c3c30b2bf12'
r=np.load(d/'native_support.npz');o=np.load(d/'role_exchange.npz');f=np.load(d/'role_peer.npz')
for t,k in [('code','role_peer'),('nt','native_ties'),('rm','refine_measure')]:
    assert f[t]==sha(p.with_name(k+'.py'))
assert f['ref']==sha(d/'native_support.npz') and f['prior']==sha(d/'role_exchange.npz')
assert f['n']==1024 and list(f['seeds'])==[42,43]
print(f['gpu'],f['code'],sha(d/'role_peer.npz'))
g=r['g'];n=np.bincount(g[r['s']])
W=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
m=W@n
def stat(label,v,den=None):
    x=100*(W@v)/(m if den is None else W@den)
    assert np.isfinite(x).all()
    lo,hi=np.quantile(x[1:],[.025,.975])
    print('%s %+.6f [%.6f, %.6f] %d/25'%(label,x[0],lo,hi,(v>0).sum()))
    return lo,hi
x=f['x'];h=o['x'][:,0,:,3:]
assert x.shape==(2,25,4,9) and np.isfinite(x).all()
actual=np.stack([h[:,8:].sum(1),h[:,14],h[:,8],h[:,:8].sum(1)],1)
err=100*(x[:,:,:,:2]-actual).sum(1)/n.sum()
print('exact mass and redraw',100*actual.sum(0)/n.sum())
print('errors by seed',err)
assert abs(err[:,:2]).max()<.05
np.testing.assert_allclose(x[:,:,:,5],x[:,:,:,1]-x[:,:,:,2],atol=1.e-8,rtol=0)
np.testing.assert_allclose(x[:,:,:,6],x[:,:,:,3]-x[:,:,:,2],atol=1.e-8,rtol=0)
for j,key in enumerate(['persistent','both source captions only','all fail','other']):
    print(key)
    u=x.mean(0)[:,j,:]
    a,b,c,z,r0,l0,p0,h0,h1=u.T
    assert u[:,1:5].min()>=0 and (u[:,1:5]<=a[:,None]+1e-9).all()
    stat('mass',a)
    for name,col in [('same',b),('other',c),('photo',z),('outside',r0),('same-other',l0),('photo-other',p0),
                     ('same-other source majority',h0-h1)]:
        stat(name+' %',col,a)
    stat('shared excess error relative to other sources',-l0)
    for i,seed in enumerate(f['seeds']):
        t=x[i,:,j].sum(0)
        print(seed,'same,other,photo,outside %',np.round(t[1:5]*100/t[0],5))
print('class contributions for image-only rescue')
for label,row in zip(np.load(d/'radial_loss.npz')['names'],x.mean(0)[:,1]):
    h=row[0]
    print(label,'%.4f'%(100*h/n.sum()),np.round(100*row[1:5]/h,4) if h>0 else '-')
