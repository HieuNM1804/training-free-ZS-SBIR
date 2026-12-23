"""Influence of query classes and interaction in the diagnostic 2 by 2 design."""
from pathlib import Path
import numpy as np, hashlib
p=Path(__file__).resolve().parents[2]/'docs/results/ext1-pair-replay'
assert hashlib.sha256((p/'partition_ap.npz').read_bytes()).hexdigest()=='52330a89543d8ca879521810077aeff6abf918d42520ebee96c8ad959a61116c'
a=np.load(p/'partition_ap.npz');y=np.load(p.parent/'ext1-visual-error-audit/results/zero.npz')['class_id']
n=np.bincount(y);assert len(n)==25 and n.sum()==14179
w=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
for key in ('initial','proxy'):
    A,B,W,T=a[key][:,:4].T*100
    print(key)
    for label,v in [('between first',B-A),('between last',T-W),('within first',W-A),('within last',T-B),('interaction',T-B-W+A),('between-within',B-W),('total',T-A)]:
        t=np.bincount(y,weights=v)
        loo=(t.sum()-t)/(n.sum()-n)
        ci=np.quantile((w@t)/(w@n),[.025,.975])
        print('%s micro %.5f [%.5f, %.5f] macro %.5f minus-one [%.5f, %.5f] negative %d/25'%(label,v.mean(),*ci,(t/n).mean(),loo.min(),loo.max(),(t<0).sum()))
