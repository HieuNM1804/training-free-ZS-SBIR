from pathlib import Path
import numpy as np,hashlib
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
sha=lambda x:hashlib.sha256(x.read_bytes()).hexdigest()
assert sha(d/'cls_vote-plan.md')=='5cec138c180bcc2934bceb0b603f6ffb1e2d9d25938af8df6d4493af4add9444'
assert sha(d/'cls_vote.npz')=='f0d82e2a30b1900bbae6b3a94a0ca681361795ec46fe6106c17309c6e69e4ed0'
z=np.load(d/'cls_vote.npz');X=z['X'].astype(float);G=z['G'].astype(float);y=z['y'];c=z['c'];keys=z['keys']
assert z['code']==sha(p.with_name('cls_vote.py'))
assert np.array_equal(y,np.load(d/'word_collision.npz')['y'][z['ids']])
i,j=np.triu_indices(25,1);b=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000);w=b[:,i]*b[:,j];w=w/w.sum(1,keepdims=True)
def win(x):return np.mean(x>0)+.5*np.mean(x==0)
# Replace only the mean shift across the 23 outside classes or only the remaining change.
def contrast(native,removed):
    scores=np.stack([removed@G.T,native@G.T]);M=np.stack([scores[:,y==k].mean(1) for k in range(25)],1);out=[]
    for k,l in zip(i,j):
        a=np.flatnonzero(c==k);b0=np.flatnonzero(c==l)
        def diff(u):return u[...,a,None]-u[...,None,b0]
        h=diff((M.sum(1)-M[:,k]-M[:,l])/23)
        u=diff(scores[:,y==k])-h[:,None];v=diff(scores[:,y==l])-h[:,None]
        e=np.array([.5*(win(u[r]+h[t])+win(-v[r]-h[t])) for r in (0,1) for t in (0,1)])
        a0,a1,b1,b2=e;offset=(a1-a0+b2-b1)/2;other=(b1-a0+b2-a1)/2
        assert abs(offset+other-(b2-a0))<1e-10
        out.append([*e,offset,other,b2-a1-b1+a0])
    return 100*np.array(out)
print('restore to native. off offMeanOn offResidualOn native meanShapley residualShapley interaction')
for name,v in zip(keys[1:],X[1:]):
    a=contrast(X[0],v);print(name);print(np.round(np.vstack([a.mean(0),np.quantile(w@a,[.025,.975],axis=0)]),5))
