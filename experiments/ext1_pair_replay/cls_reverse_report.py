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
assert sha(d/'cls_reverse-plan.md')=='0426b28d1305904b2a27f0a8763d5d6d40d36ddb03649daa09eeeb8b1ed57c1c'

def events(L,R):
    bad=((L[0]>0)&(L[1]<0)).mean(0);good=((L[0]<0)&(L[1]>0)).mean(0)
    lost=((R[0]>0)&(R[1]<0)).mean(0);gain=((R[0]<0)&(R[1]>0)).mean(0)
    return np.array([(bad*lost).mean(),(good*gain).mean(),(bad*lost-good*gain).mean(),.5*(bad+lost).mean(),.5*(good+gain).mean()])

def run(U,V,check):
    S=np.stack([U@G.T,V@G.T]);out=[];ctrl=[]
    for k,l in zip(i,j):
        a=np.flatnonzero(c==k);b=np.flatnonzero(c==l)
        def margins(q):
            h=S[:,y==q];return (h[:,:,a,None]-h[:,:,None,b]).reshape(2,h.shape[1],-1)
        u,v=margins(k),margins(l);out.append(events(u,-v))
        if check:
            sd=S[:,:,(c!=k)&(c!=l)].std(-1);assert sd.min()>0
            r,t=u/sd[:,y==k,None],v/sd[:,y==l,None]
            assert np.array_equal(events(r,-t),out[-1])
            h=[bounds(a.T,b.T) for a,b in zip(r,t)]
            ctrl.append([(h[0][b]-h[1][b]).mean() for b in [0,2]])
    return 100*np.asarray(out),100*np.asarray(ctrl)

def report(k,a):
    print(k);print(np.round(np.vstack([a.mean(0),np.quantile(w@a,[.025,.975],axis=0)]),7))
print('both harmed, both helped, net harm, marginal harm, marginal gain in percentage points')
for code,Q in zip(keys[1:],X[1:]):
    A,B=run(Q,X[0],code in ('no_final_mlp','no_ln_post_bias'));report(code,A)
    if len(B):report('SD diagnostic off - on, floor and AUC',B)
    if code=='no_ln_post_bias':assert not A[:,:2].any()
