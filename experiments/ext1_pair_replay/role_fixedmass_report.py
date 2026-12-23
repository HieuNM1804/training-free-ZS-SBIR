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
import torch
file=d.parents[2]/'baselines/text601_k8_sum/raw-text-bank.pt'
assert sha256(file.read_bytes()).hexdigest()=='c7ef4b484b47cac539b3127a4f19c7eda3ea48efd7892f4e7e761d43950a0b1e'
r=torch.load(file,weights_only=True,map_location='cpu');T,F=[unit(r[k].double().numpy()) for k in ['source','target']]
assert T.shape==F.shape==(601,512)
def posterior(x,t):
    z=100*(unit(x)@t.T);e=np.exp(z-z.max(1,keepdims=True));return e/e.sum(1,keepdims=True)
h=(U.mean(0)+V.mean(0))/2;g=(U.mean(0)-V.mean(0))/2
R=a['X'][6].astype(float);assert a['keys'][6]=='no_ln_post_bias'
def heads(x,t):
    a=posterior(x,t);b=posterior(x-h,t)
    def swap(u,v):
        r=np.empty_like(u);idx=u.argsort(1,kind='stable');np.put_along_axis(r,idx,np.sort(v,axis=1),axis=1)
        np.testing.assert_allclose(np.sort(r,axis=1),np.sort(v,axis=1),atol=1e-14)
        return r
    return a,swap(a,b),swap(b,a),b
out=[]
for i,j in zip(I,J):
    h=((U+V).sum(0)-(U+V)[i]-(U+V)[j])/46
    u,v=(y==i)|(y==j),(c==i)|(c==j)
    row=[]
    A=heads(Q[u],T);B=heads(P[v],F)
    for k,l in [(0,0),(1,1),(2,2),(3,3),(2,0),(0,2)]:
        S=A[k]@B[l].T
        def win(r,t):
            x=S[y[u]==r];z=x[:,c[v]==r,None]-x[:,None,c[v]==t]
            return 50*((z>0).mean()+.5*(z==0).mean())
        row.append(win(i,j)+win(j,i))
    out.append(row)
X=np.array(out).T;a,b,c,e,s,t=X
print('outside both classes, raw, masses, order, both, order S, order P',np.round(X.mean(1),6))
np.testing.assert_allclose(a.mean(),94.74233,rtol=0,atol=1e-5)
for tag,x in [('full',e-a),('fixed mass',c-a),('mass',b-a),('order S',s-a),('order P',t-a),('order S-P',s-t),('interaction',c+a-s-t)]:
    v=W@x;print(tag, round(v[0],6),np.round(np.quantile(v[1:],[.025,.975]),6),int((x>0).sum()))
