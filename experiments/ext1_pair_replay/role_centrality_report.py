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
def upper(x,t,r):
    # Count exact winners for alpha >= 0. Ties have half weight.
    a=np.broadcast_to(r,x.shape).ravel();b=np.broadcast_to(-r,t.shape).ravel()
    v=np.r_[x.ravel(),-t.ravel()];c=np.r_[a,b]
    wt=np.r_[np.full(x.size,50/x.size),np.full(t.size,50/t.size)]
    base=wt@((v>0)+.5*(v==0));right=wt@((v>0)|((v==0)&(c<0)))+.5*wt@((v==0)&(c==0))
    valid=((v>0)&(c>0))|((v<0)&(c<0))
    if not valid.any():return max(base,right)
    a=v[valid]/c[valid];w=-np.sign(c[valid])*wt[valid]
    ix=a.argsort();a=a[ix];w=w[ix];last=np.r_[a[1:]!=a[:-1],True]
    return max(base,right,right+w.cumsum()[last].max())
def check():
    rng=np.random.default_rng(42)
    for _ in range(1024):
        x,t,r=[rng.integers(-3,4,size=(n,2,2)).astype(float) for n in [2,3,1]]
        r=r[0]
        points=np.unique(np.r_[0.,(x[:,r!=0]/r[r!=0]).ravel(),(t[:,r!=0]/r[r!=0]).ravel()]);points=points[points>=0]
        pts=np.r_[points,(points[1:]+points[:-1])/2,points[-1]+1]
        def direct(h):
            return 50*((x>r*h).mean()+.5*(x==r*h).mean()+(t<r*h).mean()+.5*(t==r*h).mean())
        assert abs(upper(x,t,r)-max(map(direct,pts)))<1e-9
    print('1024 exhaustive toy problems with ties OK')
check()
Q,P=a['X'][0].astype(float),a['G'].astype(float)
S=Q@P.T;U=np.stack([S[y==i].mean(0) for i in range(25)])
V=np.stack([P[c==i].mean(0) for i in range(25)])@P.T
out=[]
for i,j in zip(I,J):
    l,r=np.where(c==i)[0],np.where(c==j)[0]
    def diff(x):return x[...,l,None]-x[...,None,r]
    def held(x):return diff((x.sum(0)-x[i]-x[j])/23)
    x,t=diff(S[y==i]),diff(S[y==j]);u,v=held(U),held(V)
    h,g=(u+v)/2,(u-v)/2
    def acc(k):return 50*((x>k).mean()+.5*(x==k).mean()+(t<k).mean()+.5*(t==k).mean())
    b=max(upper(x,t,v),upper(x,t,-v))
    assert b+1e-8>=max(acc(0),acc(v),acc(-v))
    out.append([acc(0),acc(h),acc(v),b,acc(h)-acc(v),acc(h)-b])
X=np.array(out);print('raw, common, candidate mean, signed candidate mean bound, differences')
print(np.round(X.mean(0),6));print(np.round(np.quantile(W[1:]@X,[.025,.975],0),6));print('wins',(X[:,4:]>0).sum(0))
