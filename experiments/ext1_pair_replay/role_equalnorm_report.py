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
def stats(Q,P,y,c):
    S=Q@P.T;u=np.stack([Q[y==k].mean(0) for k in range(25)])@P.T
    v=np.stack([P[c==k].mean(0) for k in range(25)])@P.T
    U=np.stack([Q[y==k].mean(0) for k in range(25)])
    V=np.stack([P[c==k].mean(0) for k in range(25)])
    data=[]
    for i,j in zip(I,J):
        a,b=np.where(c==i)[0],np.where(c==j)[0]
        def diff(x):return x[...,a,None]-x[...,None,b]
        def held(x):return diff((x.sum(0)-x[i]-x[j])/23)
        x,t=diff(S[y==i]),diff(S[y==j]);q,p=held(u),held(v)
        def win(z):return (z>0).mean()+.5*(z==0).mean()
        def acc(k):return 50*(win(x-k)+win(k-t))
        common,gap=(q+p)/2,(q-p)/2
        M=lambda v:(v.sum(0)-v[i]-v[j])/23
        a1,b1=M(U),M(V)
        l,h=np.linalg.norm((a1+b1)/2),np.linalg.norm((a1-b1)/2)
        ag,ac=acc(gap),acc(common);sh,lg=acc(common*h/l),acc(gap*l/h)
        data.append([l,h,sh,ag,sh-ag,ac,lg,ac-lg])
    return np.array(data)
print('common length, gap length, small common, small gap, diff, large common, large gap, diff')
Q,P=a['X'][0].astype(float),a['G'].astype(float)
for rev in (False,True):
    x=stats(P,Q,c,y) if rev else stats(Q,P,y,c)
    print('reverse' if rev else 'forward',np.round(x.mean(0),5))
    print('95%',np.round(np.quantile(W[1:]@x,[.025,.975],0),5))
    for k in (4,7):
        print(k,'wins',int((x[:,k]>0).sum()),'loo min',round(min(x[(I!=i)&(J!=i),k].mean() for i in range(25)),6))
