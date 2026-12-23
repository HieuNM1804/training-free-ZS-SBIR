from pathlib import Path
import numpy as np,hashlib
here=Path(__file__).resolve();d=here.parents[2]/'docs/results/ext1-pair-replay';sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
f=d/'replicate.npz';r=np.load(f);ref=d/'spatial.npz'
assert sha(f)=='ede5595beb889a6ad2f0964d7a5e2ee3384d5feeb9f068f9286d1e84708387f2' and sha(d/'replicate-plan.md')=='92f884bb3764740451a2a88325886ba5c62b0b5d7c88d40f67198854f13107f5'
assert r['code']==sha(here.with_name('replicate.py')) and r['ref']==sha(ref) and r['sp']==sha(here.with_name('spatial.py')) and np.array_equal(r['cache'],np.load(ref)['cache'])
assert r['counts'].sum()==2499
W=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
def show(k,v):print(k,*np.round([v[0],*np.quantile(v[1:],[.025,.975])],6))
def estimate(x):
    U=W[:,:,None]*W[:,None,:]*(1-np.eye(25));a=W@x[:,:,0].T/25;b=W@x[:,:,1].T/25
    c=U.reshape(len(W),-1)@x[:,:,2:].reshape(3,-1).T/U.sum((1,2))[:,None]
    s=a-b;t=b-c;assert t.min()>0
    return np.c_[s,t,s/t,t[:,1]/np.sqrt(t[:,0]*t[:,2])].T
allx=np.stack([estimate(x) for x in r['x']]);assert np.allclose(r['x'][:,2,:,0],1,atol=1e-6)
for label,T in zip(['global','M','B','R','R-global','R-B'],[*allx,allx[3]-allx[0],allx[3]-allx[2]]):
    print(label)
    for k,v in zip(['source SS','source SP','source PP','class SS','class SP','class PP','ratio SS','ratio SP','ratio PP','alignment'],T):show(k,v)
