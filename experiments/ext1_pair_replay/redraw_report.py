"""Conditional contrasts on the same sketch source and the same pair of gallery rows."""
from pathlib import Path
import numpy as np, hashlib, json
here=Path(__file__).resolve(); d=here.parents[2]/'docs/results/ext1-pair-replay'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
ref=np.load(d/'rank-diagnostic.npz')
assert str(ref['code'])==sha(here.with_name('rank_diagnostic.py'))
boot=np.random.default_rng(42).multinomial(25,np.full(25,1/25),5000)
a=[]
for seed in [46,47]:
    p=np.load(d/f'redraw-{seed}.npz'); x=p['table']
    assert str(p['code'])==sha(here.with_name('redraw.py')) and max(p['err'])<1e-5
    assert all(p[k]==ref[k] for k in ('q','g')) and x.shape==(25,5,8) and np.isfinite(x).all()
    np.testing.assert_allclose(x[:,:,0].sum(1),ref['table'][:,:,0].sum(1),atol=1e-8)
    if seed==46:
        np.testing.assert_allclose(x[:,:,0],ref['table'][:,:,0],atol=1e-9)
        np.testing.assert_allclose(x[:,:,1],ref['table'][:,:,2]-ref['table'][:,:,1],atol=1e-6)
    print(seed,'D(q)-D(r)',(x[:,:,1]-x[:,:,2]).sum(0)[:4]/x[:,:,0].sum(0)[:4]);a.append(x)
x=np.mean(a,0)
def ratio(num,w):return np.r_[num.sum()/w.sum(),(boot@num)/(boot@w)]
def show(name,arr):
    lo,hi=np.quantile(arr[1:],[.025,.975]);print(f'{name:17s} {arr[0]:.6f} [{lo:.6f}, {hi:.6f}]')
changes=[]
for i,group in enumerate('ABCD'):
    w,q,r,gt,swap,qpos,rneg,reverse=x[:,i].T;print(group)
    changes.append(ratio(q-r,w))
    for key,val in [('Dq',q),('Dr',r),('difference',q-r),('Dq>Dr',gt),('positive to neg',swap),('negative to pos',reverse)]:show(key,ratio(val,w))
show('A minus B',changes[0]-changes[1]);show('D minus C',changes[3]-changes[2])
