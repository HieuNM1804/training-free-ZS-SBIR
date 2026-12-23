"""Can an additive displacement account for the V-induced change in AP loss?"""
from pathlib import Path
import numpy as np,hashlib
here=Path(__file__).resolve();d=here.parents[2]/'docs/results/ext1-pair-replay'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
f=d/'offset.npz'
assert sha(f)=='b348519684dc28da29bc12118ecd68eccfd64f15f8a90fcd819b5299b1cd804a'
r=np.load(f);assert r['code']==sha(here.with_name('offset.py')) and r['ref']==sha(d/'rivals.npz') and r['dependency']==sha(here.with_name('rivals.py'))
x=r['x'];assert np.isfinite(x).all() and x.shape==(25,2,4,25)
z=np.load(d.parent/'ext1-visual-error-audit/results/zero.npz');y=z['class_id'];s=z['source_id'];R=np.load(d/'rivals.npz')['x'];rng=np.random.default_rng(42)
base=[]
for c in range(25):
    ids=rng.permutation(np.unique(s[y==c])).reshape(2,50)
    base.append(np.stack([R[:,np.isin(s,t)].mean(1) for t in ids[::-1]]))
base=np.stack(base);mask=1-np.eye(25)[:,None,:]
def center(t):return (t-t.sum(-1,keepdims=True)/24)*mask*100
def prod(t,v):return (t*v[:,::-1]).sum((1,2))/2
W=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
def show(name,val):print(name,*[round(float(v),5) for v in (val[0],*np.quantile(val[1:],[.025,.975]))])
print(sha(f))
for i,side in enumerate(['sketch','photo']):
    T=center(base[:,:,2]-base[:,:,i]);TT=W@prod(T,T)
    show('actual gain over old',100*(W@(base[:,:,i]-base[:,:,2]).sum(-1).mean(1))/25)
    for k,key in enumerate(['common','class']):
        P=center(x[:,:,2*i+k]-base[:,:,i]);PP=W@prod(P,P);TP=W@prod(T,P)
        print(side,key,'min covariance',PP.min()/25);show('projection',TP/TT);show('residual',(W@prod(T-P,T-P))/TT)
        if PP.min()>0:show('alignment',TP/np.sqrt(TT*PP))
        show('gain over final',100*(W@(base[:,:,2]-x[:,:,2*i+k]).sum(-1).mean(1))/25)
        show('gain over old',100*(W@(base[:,:,i]-x[:,:,2*i+k]).sum(-1).mean(1))/25)
