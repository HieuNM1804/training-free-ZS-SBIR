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
assert sha(d/'cls_floor-plan.md')=='0a4daafb9509c1297681b62d9bf55f3d66636eb14770b91b4e1a3a6e191fedb4'
from itertools import product

def bounds(u,v):
    m,n=u.shape[1],v.shape[1];z0=np.hstack([u,v]);idx=z0.argsort(1,kind='stable');z1=np.take_along_axis(z0,idx,1);is_a=idx<m
    a=np.cumsum(is_a,1);b=np.arange(1,m+n+1)-a
    risk=(a/m+1-b/n)*.5;ties=z1[:,1:]==z1[:,:-1];risk[:,:-1][ties]=1
    auc=(is_a*b).sum(1)/(m*n)
    for h in np.where(ties.any(1))[0]:auc[h]=win(u[h,:,None]-v[h,None,:])
    weak=.5*np.minimum((u<0).mean(1),(v>0).mean(1))
    return risk.min(1),weak,auc
r=np.array(list(product([-1,0,1],repeat=6)));U,V=r[:,:2],r[:,2:];fixed,weak,auc=bounds(U,V)
assert np.allclose(auc,[win(a[:,None]-b) for a,b in zip(U,V)])
assert np.allclose(fixed,np.min([((U<t).mean(1)+(V>t).mean(1))/2 for t in [-1.5,-.5,.5,1.5]],0)) and (weak<=fixed+1e-12).all()
def run(x):
    S=x@G.T;M=np.array([S[y==k].mean(0) for k in range(25)]);out=[]
    for k,l in zip(i,j):
        a=np.flatnonzero(c==k);f=np.flatnonzero(c==l)
        def dif(o):return (o[...,a,None]-o[...,None,f]).reshape(-1,len(a)*len(f)).T
        u=dif(S[y==k]);v=dif(S[y==l]);h=dif((M.sum(0)-M[k]-M[l])/23)
        raw=(win(-u)+win(v))/2;ctr=(win(h-u)+win(v-h))/2;fixed,weak,auc=bounds(u,v)
        assert fixed.mean()<=min(raw,ctr)+1e-10 and (weak<=fixed+1e-10).all()
        out.append([raw,ctr,fixed.mean(),weak.mean(),auc.mean()])
    return np.array(out)*100

def summarize(r):
    m=np.vstack([r.mean(0),w@r]);return np.column_stack([m,100*m[:,2]/m[:,0],100*m[:,3]/m[:,0]])
print('errors raw, centered, fixed-shift floor, rescaled floor, AUC, percentages of raw errors for both floors')
for code,Q in zip(keys,X):
    R=run(Q);m=summarize(R);print(code,flush=True)
    if code=='native':base=m
    else:
        v=m-base;print('change fixed floor, AUC',np.round(np.vstack([v[0],np.quantile(v[1:],[.025,.975],axis=0)])[:,[2,4]],6))
    print(np.round(np.vstack([m[0],np.quantile(m[1:],[.025,.975],axis=0)]),6),flush=True)
