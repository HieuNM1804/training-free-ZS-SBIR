"""Equal class-pair comparison on the stored 1024 x 1024 Ext-1 diagnostic sample."""
from pathlib import Path
from hashlib import sha256
import numpy as np
d=Path(__file__).resolve().parents[2]/'docs/results/ext1-pair-replay'
f=d/'cls_vote.npz'
assert sha256(f.read_bytes()).hexdigest()=='f0d82e2a30b1900bbae6b3a94a0ca681361795ec46fe6106c17309c6e69e4ed0'
a=np.load(f);assert tuple(a['keys'][:2])==('native','no_final_mlp')
y,c=a['y'],a['c'];I,J=np.triu_indices(25,1)
w=np.random.default_rng(42).multinomial(25,[.04]*25,5000)
W=w[:,I]*w[:,J];W=np.vstack([np.ones(300),W]);W/=W.sum(1,keepdims=True)
Q,P=a['X'][0].astype(float),a['G'].astype(float)
def norm(x):return np.linalg.norm(x,axis=-1,keepdims=True)
def unit(x):return x/norm(x)
U=np.stack([Q[y==i].mean(0) for i in range(25)])
V=np.stack([P[c==i].mean(0) for i in range(25)])
assert a['keys'][6]=='no_ln_post_bias'
R=a['X'][6].astype(float)
# A common affine bias must lie in every span(native, bias-free).
# Recover its ray from two stored probes for a diagnostic, never a descriptor.
def axis(i,j):
    u=unit(R[i]);v=unit(R[j]);z=unit(Q[j]-(Q[j]@v)*v)
    def reject(x):return x-(x@v)*v-(x@z)*z
    h=reject(u);return unit(Q[i]-u*(reject(Q[i])@h)/(h@h))
b=axis(0,1);print('replicate cosine',round(float(b@axis(2,3)),10))
def remove(x):return x-np.outer(x@b,b)
err=norm(unit(remove(Q))-unit(remove(R))).max();print('max normalized residual %.2e'%err);assert err<1e-5
for vec in (U.mean(0)+V.mean(0),U.mean(0)-V.mean(0)):
    print('squared overlap',round(float((unit(vec)@b)**2),6))
rows=[]
for u,v in [(Q,P),(R,P),(remove(Q),P),(remove(Q),remove(P))]:
    S=unit(u)@unit(v).T
    res=[]
    for i,j in zip(I,J):
        def one(k,l):
            x=S[y==k];t=x[:,c==k,None]-x[:,None,c==l];return 50*((t>0).mean()+.5*(t==0).mean())
        res.append(one(i,j)+one(j,i))
    rows.append(res)
x=np.array(rows).T;print('raw, bias-free, projected sketch, projected both',np.round(x.mean(0),5))
for i,j in [(1,0),(2,0),(3,0),(2,1),(3,1),(3,2)]:
    a=W@(x[:,i]-x[:,j]);print(i,j,round(a[0],5),np.round(np.quantile(a[1:],[.025,.975]),5))
