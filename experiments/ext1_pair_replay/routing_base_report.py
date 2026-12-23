"""Conditional fixed-reference paired bootstrap for common image movements."""
from pathlib import Path
from hashlib import sha256
import numpy as np

D=Path(__file__).resolve().parents[2]/'docs/results/ext1-pair-replay'
f=np.load(D/'routing_base.npz');b=np.load(D/'routing_class.npz');y=np.load(D/'word_collision.npz')['y'];v=f['x']
assert str(f['code'])==sha256(Path(__file__).with_name('routing_base.py').read_bytes()).hexdigest()
assert str(f['evaluator'])==str(b['evaluator'])
w=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
def show(k,z,den=np.ones(len(y))):
    t=np.bincount(y,z);n=np.bincount(y,den);lo,hi=np.quantile((w@t)/(w@n),[.025,.975]);assert n.min()>0
    print(f'{k:<28} {t.sum()/n.sum():+.7f} [{lo:+.7f},{hi:+.7f}] {sum(t>0):2}/25 positive')


assert v.shape==(14179,6) and np.isfinite(v).all()
ref=b["x"][:,:25].reshape(-1,5,5)[:,0]
e=abs(v[:,0]-ref[:,0]).max();print(f["code"],f["gpu"],"endpoint max AP error",e)
assert e<1e-12
np.testing.assert_allclose(v[:,4],ref[:,2],atol=1e-7,rtol=0)
np.testing.assert_allclose(v[:,0]+v[:,1]-v[:,2],v[:,3],atol=1e-12,rtol=0)
base,fix,harm,end,win0,win1=v.T*100
for k,z in [("base AP",base),("repair",fix),("break",harm),("net pair diagnostic",end-base),("source win baseline",win0),("source win difference",win1-win0)]:show(k,z)

