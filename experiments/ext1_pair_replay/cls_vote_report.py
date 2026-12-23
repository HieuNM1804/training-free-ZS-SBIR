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
def measure(Q):
    S=Q@G.T;M=np.stack([S[y==k].mean(0) for k in range(25)]);total=M.sum(0);out=[]
    for k,l in zip(i,j):
        a=np.flatnonzero(c==k);f=np.flatnonzero(c==l)
        def diff(v):return v[...,a,None]-v[...,None,f]
        u=diff(S[y==k]);v=diff(S[y==l]);h=diff((total-M[k]-M[l])/23);m=diff(M[k]);n=diff(M[l]);raw=(win(u)+win(-v))/2;ctr=(win(u-h)+win(h-v))/2
        out.append([raw,ctr,ctr-raw,win(m-n),np.mean(m*n>0),np.mean((m-h)*(n-h)>0)])
    return np.array(out)*100
R=np.array([measure(q) for q in X]);print('raw centered lift assignment same same_ctr')
for k,x in zip(keys,R):
    print(k,np.round(x.mean(0),5));delta=x-R[0]
    if k!='native':print('d, lo, hi',np.round(np.vstack([delta.mean(0),np.quantile(w@delta,[.025,.975],axis=0)]),5))
