from pathlib import Path
import hashlib, numpy as np
here=Path(__file__).resolve();d=here.parents[2]/'docs/results/ext1-pair-replay';sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
assert sha(d/'rival_shape-plan.md')=='7a254a7d8f087b6ece6249ca380cfd54f72ebfb2e8e7f364a941eff5e8693dfe'
assert sha(d/'rivals.npz')=='36b13e4b4d5627905ad949f60e695bd75f8d46502b0cc6bc07f9b9dbf1f03bd4'
z=np.load(d.parent/'ext1-visual-error-audit/results/zero.npz');y=z['class_id'];src=z['source_id'];ids,ii,ix,n=np.unique(src,return_index=True,return_inverse=True,return_counts=True);k=y[ii];use=n>1
W=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])/25

def products(t):
    # Average inner products between drawings, equal weight per source.
    a=np.zeros((len(ids),t.shape[1]));np.add.at(a,ix,t)
    v=np.bincount(ix,weights=(t*t).sum(1));m=a/n[:,None]
    def avg(val):return np.bincount(k[use],weights=val[use])/np.bincount(k[use])
    c=np.bincount(k[use]);u=np.stack([avg(t0) for t0 in m.T],1)
    same=avg(((a*a).sum(1)-v)/(n*np.maximum(1,n-1)))
    diff=(c*(u*u).sum(1)-avg((m*m).sum(1)))/(c-1)
    return np.array([same,diff]),avg(v/n)

def dist(x):
    pair,diag=products(x);return 2*(diag-pair)@W.T

def show(name,v):print(name,*np.round([v[0],*np.quantile(v[1:],[.025,.975])],6))
for name,h in zip(['sketch','photo','fixed'],np.load(d/'rivals.npz')['x']):
    x=np.sqrt(h);r=np.linalg.norm(x,axis=1,keepdims=True);assert r.min()>0
    a=dist(x);b=dist(r);p=a-b;u=dist(x/r)
    top=(h==h.max(1,keepdims=True));t=products(top/top.sum(1,keepdims=True))[0]@W.T
    print(name)
    for label,q in [('total',a),('radial',b),('composition',p),('fraction',p/a),('unit',u),('same peak',t)]:
        for key,val in zip(['within','across','contrast'],[q[0],q[1],q[0]-q[1]]):show(label+' '+key,val)
