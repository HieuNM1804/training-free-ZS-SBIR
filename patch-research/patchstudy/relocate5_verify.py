"""Independent verification. The ink and damage strata are descriptive only."""
from pathlib import Path
import numpy as np, hashlib, json

def verify(root,j):
    files=[]
    for v in ['pilot','rest']:
        p=root/f'relocate5_{v}_{j}.npz'
        assert hashlib.sha256(p.read_bytes()).hexdigest() in (root/f'relocate5{v}.log').read_text()
        files.append(dict(np.load(p)))
    join=lambda key: np.concatenate([a[key] for a in files])
    order=join('ids').argsort();ap=join('ap')[order].astype(float);x=join('x')[order].astype(float);y=join('y')[order]
    assert np.array_equal(join('ids')[order],np.arange(len(ap)))
    assert np.all(np.diff(x[:,:,1],axis=1)<=0) and np.all(np.diff(np.sort(x[:,:,0],axis=1),axis=1)>0)
    from itertools import combinations
    pairs=list(combinations(range(5),2));rows=[];base=ap[:,0];groups={}
    for idx,(i,k) in enumerate(pairs):
        fi=ap[:,i+1]>base;fk=ap[:,k+1]>base;use=fi^fk
        di=np.where(fi,i,k);dk=i+k-di;n=np.arange(len(y))
        before=x[n,di,3];other=x[n,dk,3];same=ap[:,16+2*idx];moved=ap[:,17+2*idx]
        z=np.where(fi,moved-same,same-moved)
        ok=(np.minimum(before,other)>=.001)&(np.maximum(before,other)<=2*np.minimum(before,other))
        diff=abs(ap[:,6+idx]-base)
        for name,sel in [('primary',use),('matched',use&ok),('low_change',use&(diff<=5)),('both',use&ok&(diff<=5)),('more_ink',use&(before>2*other)),('less_ink',use&(other>2*before))]:
            groups.setdefault(name,[]).append(np.where(sel,np.where(z==0,0.5,z>0),np.nan))
    for name,items in groups.items():
        m=np.array(items).T;keep=np.isfinite(m).any(1);t=np.nanmean(m[keep],axis=1);u,ix=np.unique(y[keep],return_inverse=True);ix=ix.ravel();k=len(u)
        w=np.random.default_rng(42).multinomial(k,np.ones(k)/k,10000);ci=np.quantile((w@np.bincount(ix,weights=t))/(w@np.bincount(ix)),[.025,.975]);rows.append([j,name,len(t),int(np.isfinite(m).sum()),t.mean(),*ci])
    return rows
