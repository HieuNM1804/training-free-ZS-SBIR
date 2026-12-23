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
def compare(x,target,other):
    left=x[:,target];right=x[:,other]
    q=left[:,:,None]-right[:,None,:]
    return 50*((q>0).mean()+.5*(q==0).mean())
def direction(x,y,c):
    def one(i,j):return compare(x[y==i],c==i,c==j)
    return np.array([one(i,j)+one(j,i) for i,j in zip(I,J)])
def show(key,v):
    t=W@v;print(key,round(t[0],5),np.round(np.quantile(t[1:],[.025,.975]),5),int((v>0).sum()))
prev=a['X'][1].astype(float);raw=posterior(Q,T);old=posterior(prev,T)
def swap(order,weights):
    z=np.empty_like(weights);np.put_along_axis(z,order.argsort(1,kind='stable'),np.sort(weights,axis=1),axis=1)
    np.testing.assert_allclose(np.sort(z,axis=1),np.sort(weights,axis=1));return z
score=[q@posterior(P,F).T for q in [old,swap(old,raw),swap(raw,old),raw]]
allx=[]
for rev in (False,True):
    x=np.stack([direction(s.T,c,y) if rev else direction(s,y,c) for s in score]);allx.append(x)
    print('photo query' if rev else 'sketch query',np.round(x.mean(1),5))
    u,v,w,h=x
    for tag,z in [('full',h-u),('order',.5*(w-u+h-v)),('mass',.5*(v-u+h-w)),('order at final mass',h-v)]:show(tag,z)
np.testing.assert_allclose(allx[0][3].mean(),94.742329,atol=1e-5,rtol=0)
u,v,w,h=allx[0]-allx[1];show('order fwd-rev',.5*(w-u+h-v));show('mass fwd-rev',.5*(v-u+h-w))
