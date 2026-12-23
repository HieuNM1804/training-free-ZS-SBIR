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
def rotate(x,u,v):
    h=unit(u);w=unit(v);k=h@w;f=unit(w-k*h);l=w@f
    return x+np.outer(x@h,(k-1)*h+l*f)+np.outer(x@f,-l*h+(k-1)*f)
def proj(x,u):return x-np.outer(x@unit(u),unit(u))
out=[]
for i,j in zip(I,J):
    def held(x):return (x.sum(0)-x[i]-x[j])/23
    s,p=held(U),held(V);h,g=(s+p)/2,(s-p)/2
    q=Q[(y==i)|(y==j)];b=P[c==i];t=P[c==j];m=y[(y==i)|(y==j)]==i
    def win(q,b,t):
        M=(unit(q)@unit(b).T)[:,:,None]-(unit(q)@unit(t).T)[:,None,:]
        return 50*((M[m]>0).mean()+.5*(M[m]==0).mean()+(M[~m]<0).mean()+.5*(M[~m]==0).mean())
    z=rotate(q,s,p)
    np.testing.assert_allclose(z@z.T,q@q.T,atol=1e-11)
    np.testing.assert_allclose(unit(rotate(s[None],s,p))[0],unit(p),atol=1e-11)
    A=win(q,b,t);B=win(q-h,b-h,t-h);C=win(q-g,b+g,t+g);D=win(z,b,t)
    E,F=[win(proj(q,v),proj(b,v),proj(t,v)) for v in (h,g)]
    out.append([A,B,C,D,E,F,B-C,B-D,E-F])
x=np.array(out);print('raw common gap rotation projH projG H-G H-rot projH-projG')
print(np.round(x.mean(0),5));print(np.round(np.quantile(W[1:]@x,[.025,.975],0),5));print('pairs won',(x[:,6:]>0).sum(0))
