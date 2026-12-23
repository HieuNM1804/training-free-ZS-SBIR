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
import torch
file=d.parents[2]/'baselines/text601_k8_sum/constants.pt'
assert sha256(file.read_bytes()).hexdigest()=='99a2b9a85fa78dc4892fcfcb4a13dc312b89f073e52a3afaeeb81469d8fcb7e1'
torch.set_num_threads(1);ck=torch.load(file,weights_only=True,map_location='cpu')
D,H=[ck[key].double().numpy() for key in ('domain','common')];Z=np.c_[D,H]
np.testing.assert_allclose(Z.T@Z,np.eye(5),atol=1e-6)
print('text domains, text common, both | squared overlap with image directions')
for vec in (U.mean(0)+V.mean(0),U.mean(0)-V.mean(0)):
    print([round(float(np.sum((unit(vec)@z)**2)),6) for z in [D,H,Z]])
rows=[]
for z in (None,D,H,Z):
    def cut(x):return x if z is None else x-x@z@z.T
    u=unit(cut(Q));v=unit(cut(P));S=u@v.T
    res=[]
    for i,j in zip(I,J):
        def one(k,l):
            x=S[y==k];t=x[:,c==k,None]-x[:,None,c==l];return 50*((t>0).mean()+.5*(t==0).mean())
        res.append(one(i,j)+one(j,i))
    rows.append(res)
x=np.array(rows).T;print('none, D, H, both',np.round(x.mean(0),5))
for i,j in [(1,0),(2,0),(3,0),(3,1)]:
    a=W@(x[:,i]-x[:,j]);print(i,j,round(a[0],5),np.round(np.quantile(a[1:],[.025,.975]),5))
