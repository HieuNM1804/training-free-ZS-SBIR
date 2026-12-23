"""Predict changes in loss to individual rival classes without using the target sketch."""
from pathlib import Path
import numpy as np,hashlib
here=Path(__file__).resolve();d=here.parents[2]/'docs/results/ext1-pair-replay'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
f=d/'rivals.npz'
assert sha(f)=='36b13e4b4d5627905ad949f60e695bd75f8d46502b0cc6bc07f9b9dbf1f03bd4'
r=np.load(f);assert r['code']==sha(here.with_name('rivals.py')) and r['ref']==sha(d/'readgate.npz')
x=r['x'];assert np.isfinite(x).all() and x.shape==(3,14179,25)
a=np.load(d/'readgate.npz')['x'].astype(float)[[1,5,3],:,0];z=np.load(d.parent/'ext1-visual-error-audit/results/zero.npz');y=z['class_id'];s=z['source_id'];I=np.arange(len(y));assert np.all(x[:,I,y]==0) and x.min()>=0
err=abs(1-x.sum(2)-a).mean(1);assert err.max()<1e-6
print('sha',sha(f),'error',err)
for side,l in zip(['sketch','photo'],x[:2]):
    diff=(x[2]-l)*100;valid=z['peer_count']>0;rows=np.zeros((len(s),7));rng=np.random.default_rng(42)
    for c in range(25):
        members=I[y==c];t=diff.copy();t[:,c]=0
        for h in np.unique(s[members]):
            ii=members[s[members]==h];pool=members[s[members]!=h];m=len(ii)-1
            if not m:continue
            assert np.all(z['peer_count'][ii]==m)
            peer=t[ii].sum(0)-t[ii];peer[:,c]=-np.inf
            others=t[pool].sum(0);others[c]=-np.inf
            draws=np.argpartition(rng.random((128,len(pool))),m-1,axis=1)[:,:m]
            trials=t[pool[draws]].sum(1);trials[:,c]=-np.inf
            ours=t[ii].copy();ours[:,c]=-np.inf
            rows[ii]=np.column_stack([t[ii].sum(1),t[ii].clip(min=0).sum(1),ours.max(1),t[ii].sum(1)/24,t[ii,others.argmax()],t[ii][:,trials.argmax(1)].mean(1),t[ii,peer.argmax(1)]])
    B=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000);W=np.vstack([np.ones(25),B]);u=W@np.stack([np.bincount(y,v) for v in rows.T],1)/(W@np.bincount(y[valid]))[:,None]
    print(side,'net gross oracle random all_other matched peer peer-matched all_other-random')
    val=np.column_stack([u,u[:,6]-u[:,5],u[:,4]-u[:,3]])
    print(np.round(np.vstack([val[0],np.quantile(val[1:],[.025,.975],axis=0)]),5))
