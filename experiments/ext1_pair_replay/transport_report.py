"""Offline AP decomposition in two negative reference frames."""
from pathlib import Path
import numpy as np,hashlib
here=Path(__file__).resolve();d=here.parents[2]/'docs/results/ext1-pair-replay'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
f=d/'transport.npz'
assert sha(f)=='7f62b56ca580e87361fc640d35f88031667f9342b565b5455a8a445749e6d4e3'
r=np.load(f);assert r['code']==sha(here.with_name('transport.py')) and r['ref']==sha(d/'readgate.npz')
x=r['x'];assert np.isfinite(x).all() and x.shape==(2,2,4,14179,5)
a=np.load(d/'readgate.npz')['x'].astype(float);y=np.load(d.parent/'ext1-visual-error-audit/results/zero.npz')['class_id']
lost=np.stack([np.bincount(y,a[3,:,0]-a[i,:,0])<0 for i in (1,5)])
print('sha',sha(f),'losses',lost.sum(1),'intersection',lost.all(0).sum())
for j,index in enumerate([1,5]):
    for k in range(2):
        old,p,n,b=x[j,k];diff=b-old
        error=max(abs(t[:,0]-a[i,:,0]).mean() for i,t in [(index,old),(3,b)])
        assert error<1e-6
        P=(p-old+b-n)[:,0]/2;N=(n-old+b-p)[:,0]/2
        np.testing.assert_allclose(P+N,diff[:,0],rtol=0,atol=1e-12)
        print(['sketch','photo'][j],['sd','iqr'][k],error)
        data=np.column_stack([diff[:,0]*100,P*100,N*100,diff[:,1:]])
        for key,mask in [('all',np.ones(25,bool)),('joint loss',lost.all(0)),('remaining',~lost.all(0))]:
            t=np.stack([np.bincount(y,c)[mask] for c in data.T],1);m=np.bincount(y)[mask];g=len(m)
            B=np.random.default_rng(42).multinomial(g,np.full(g,1/g),5000)
            print(key,m.sum(),'AP P N muPos sdPos scale neg100',np.round(t.sum(0)/m.sum(),5))
            print('CI',np.round(np.quantile((B@t)/(B@m)[:,None],[.025,.975],axis=0),5))
