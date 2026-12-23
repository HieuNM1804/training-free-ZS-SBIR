"""Held-out sources, test pair specificity versus a global wrong-class preference."""
from pathlib import Path
import numpy as np,hashlib
here=Path(__file__).resolve();d=here.parents[2]/'docs/results/ext1-pair-replay'
f=d/'corners.npz';assert hashlib.sha256(f.read_bytes()).hexdigest()=='03cc3ce1539f0e6566f646ad98900bb08963157a688f5db4d124276e077e5820'
x=np.load(f)['x'];z=np.load(d.parent/'ext1-visual-error-audit/results/zero.npz');y=z['class_id'];s=z['source_id'];C=np.arange(25);eye=np.eye(25,dtype=bool)
rng=np.random.default_rng(42);split=np.zeros(len(y),int)
for c in C:
    ids=rng.permutation(np.unique(s[y==c]));assert len(ids)==100
    split[np.isin(s,ids[:50])]=1
assert len(np.intersect1d(s[split==1],s[split==0]))==0
W=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
def show(tag,t,b=np.ones(25)):
    a=(W@t)/(W@b);print(tag,*[round(float(v),5) for v in (a[0],*np.quantile(a[1:],[.025,.975]))])
def center(t):return (t-t.sum(-1,keepdims=True)/24)*(~eye)
def outside(t):return ((t.sum(-2,keepdims=True)-t)/23)*(~eye)
def take(t,v):return np.take_along_axis(v,np.where(eye,-np.inf,t).argmax(-1)[...,None],axis=-1)[...,0]
def product(t):return (t[0]*t[1]).sum(-1)
for k,name in enumerate(['AP','inversions']):
    for j,side in enumerate(['sketch','photo']):
        print(name,side);delta=100*(x[2,:,:,k]-x[j,:,:,k]);a=np.array([[delta[(y==c)&(split==u)].mean(0) for c in C] for u in [0,1]])
        t=center(a);b=outside(t);R=t-.96*center(b);T=t-552/551*center(b)
        v=take(a,a[::-1]);h=take(outside(a),a[::-1]);show('row',v.mean(0));show('column',h.mean(0));show('paired gap',(v-h).mean(0))
        show('raw covariance',product(t));show('residual fraction',product(R),product(t));show('exact correction',product(T),product(t))
        if j==0:first=R
        else:show('cross side alignment',(first*R[::-1]).sum(-1).sum(0),product(first)+product(R))

# Exact correction for pure additive row + column effects with diagonal excluded.
beta=np.linspace(-2,2,25);Z=center((beta[None,:]+np.arange(25)[:,None])*(~eye))
np.testing.assert_allclose(Z,552/551*center(outside(Z)),atol=2e-14,rtol=0)
