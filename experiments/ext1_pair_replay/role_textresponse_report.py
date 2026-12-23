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
results=[]
for text in [False,True]:
    scores=[]
    for u,v in [(Q,P),(Q-h,P-h),(Q-g,P+g),(R,P)]:
        S=posterior(u,T)@posterior(v,F).T if text else unit(u)@unit(v).T
        def one(k,l):
            x=S[y==k];t=x[:,c==k,None]-x[:,None,c==l];return 50*((t>0).mean()+.5*(t==0).mean())
        scores.append([one(i,j)+one(j,i) for i,j in zip(I,J)])
    x=np.array(scores).T;results.append(x)
np.testing.assert_allclose(results[0].mean(0),[77.97123,89.58582,81.72364,83.09318],rtol=0,atol=1e-5)
for tag,x in zip(['CLS','601','601-CLS'],results+[results[1]-results[0]]):
    print(tag,'raw, subtract common, close gap, deactivate bias',np.round(x.mean(0),5))
    for i,j in [(1,0),(2,0),(3,0),(1,2)]:
        t=x[:,i]-x[:,j];w=W@t;print(i,j,round(w[0],5),np.round(np.quantile(w[1:],[.025,.975]),5),int((t>0).sum()))
