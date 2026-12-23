"""Recompute the high-cost class partition inside each class bootstrap."""
from pathlib import Path
import hashlib,numpy as np
d=Path(__file__).resolve().parents[2]/'docs/results/ext1-pair-replay';p=d/'gram_common.npz'
assert hashlib.sha256(p.read_bytes()).hexdigest()=='4c2f0ceb45e429010e4a258bbffc988a4b9180299b0732cfc1e39012e446395d'
x=np.load(p)['x'];z=np.load(d.parent/'ext1-visual-error-audit/results/zero.npz');y=z['class_id'];n=np.bincount(y);ng=np.bincount(z['photo_class'])
M=100*np.stack([x[:,y==i].mean(1) for i in range(25)],1);assert not np.any(M.diagonal(axis1=1,axis2=2))
w=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
wt=w*n/(w@n)[:,None];den=25-w[:,:,None]-w[:,None,:];ix=np.arange(25);den[:,ix,ix]=1;assert den.min()>0
for name,src in [('F',M[0]),('per',M[0]/ng),('g',M[1])]:
    # Exclude all occurrences of the query class and candidate class.
    score=((w@src)[:,None,:]-w[:,:,None]*src)/den;score[:,ix,ix]=-np.inf
    sel=np.argsort(-score,axis=2)[:,:,:6];flag=np.zeros_like(score,dtype=bool);np.put_along_axis(flag,sel,True,axis=2)
    assert not flag[:,ix,ix].any()
    overlap=(wt*(flag&flag[:1]).sum(2)).sum(1)/6
    print(name,'overlap',np.round(np.quantile(overlap[1:],[.025,.5,.975]),4))
    for a,b in [(0,2),(0,1),(1,2)]:
        diff=M[a]-M[b];hi=(wt*(diff*flag).sum(2)).sum(1);total=wt@diff.sum(1);rest=total-hi
        for key,v in [('high',hi),('rest',rest),('high-half',hi-.5*total)]:
            print('FgA'[a]+'->'+'FgA'[b],key,'%.6f [%.6f, %.6f]'%(v[0],*np.quantile(v[1:],[.025,.975])))
