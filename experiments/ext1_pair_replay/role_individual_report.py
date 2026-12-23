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
    data=[]
    for i,j in zip(I,J):
        a,b=np.where(c==i)[0],np.where(c==j)[0]
        def diff(x):return x[...,a,None]-x[...,None,b]
        def held(x):return diff((x.sum(0)-x[i]-x[j])/23)
        x,t=diff(S[y==i]),diff(S[y==j]);q,p=held(u),held(v)
        def win(z):return (z>0).mean()+.5*(z==0).mean()
        def acc(k):return 50*(win(x-k)+win(k-t))
        A=acc(0);B=acc(q-p);C=acc(q);D=acc(p)
        data.append([A,B,C,D,B-A,C-A,C-B,D-A])
    return np.array(data)
print('raw remove-gap remove-query remove-candidate gap-gain query-gain query-over-gap candidate-gain')
for rev in (False,True):
    vals=[]
    for k in (1,0):
        Q,P=a['X'][k].astype(float),a['G'].astype(float)
        X=stats(P,Q,c,y) if rev else stats(Q,P,y,c);vals.append(X)
        print('reverse' if rev else 'forward',a['keys'][k],np.round(X.mean(0),5))
        if k==0 and not rev:assert abs(X[:,0].mean()-77.971)<.003
        print('95%',np.round(np.quantile(W[1:]@X[:,4:],[.025,.975],0),5))
    V=W@(vals[1]-vals[0]);print('MLP',np.round(V[0],5),np.round(np.quantile(V[1:],[.025,.975],0),5))
