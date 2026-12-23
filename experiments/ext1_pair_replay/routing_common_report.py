"""Conditional fixed-reference paired bootstrap for common image movements."""
from pathlib import Path
from hashlib import sha256
import numpy as np

D=Path(__file__).resolve().parents[2]/'docs/results/ext1-pair-replay'
f=np.load(D/'routing_common.npz');b=np.load(D/'routing_class.npz');y=np.load(D/'word_collision.npz')['y'];v=f['x']
assert str(f['code'])==sha256(Path(__file__).with_name('routing_common.py').read_bytes()).hexdigest()
assert str(f['source'])==str(b['code']) and str(f['evaluator'])==str(b['evaluator'])
assert v.shape==(14179,4,4) and np.isfinite(v).all()
x=b['x'][:,25:].reshape(-1,4,6);inv=1-b['x'][:,0];unit=np.ones(len(inv))
diff=np.stack([v[:,:,0]-x[:,:,4]+x[:,:,5],v[:,:,2]-x[:,:,0]+x[:,:,1]])
print(f['code'],f['gpu'],f['err'],'max replication diff',abs(diff).max())
assert abs(diff).max()<2e-6
w=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
def show(k,z,den):
    t=np.bincount(y,z);n=np.bincount(y,den);lo,hi=np.quantile((w@t)/(w@n),[.025,.975]);assert n.min()>0
    print(f'{k:<28} {t.sum()/n.sum():+.7f} [{lo:+.7f},{hi:+.7f}] {sum(t>0):2}/25 positive')
for mode,i in [('native',0),('unit',2)]:
    for side,h in [('sketch',v[:,i]),('photo',v[:,i+1]),('contrast',v[:,i+1]-v[:,i])]:
        print(mode,side)
        a,c,m,n=h.T
        for lab,z,den in [('error shared',c,inv),('error interaction',a-c,inv),('source shared',n,unit),('source interaction',m-n,unit)]:show(lab,z,den)
