"""Conditional fixed-reference paired bootstrap for common image movements."""
from pathlib import Path
from hashlib import sha256
import numpy as np

D=Path(__file__).resolve().parents[2]/'docs/results/ext1-pair-replay'
f=np.load(D/'routing_switch.npz');b=np.load(D/'routing_class.npz');y=np.load(D/'word_collision.npz')['y'];v=f['x']
assert str(f['code'])==sha256(Path(__file__).with_name('routing_switch.py').read_bytes()).hexdigest()
assert str(f['source'])==str(b['code']) and str(f['evaluator'])==str(b['evaluator'])
w=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
def show(k,z,den=np.ones(len(y))):
    t=np.bincount(y,z);n=np.bincount(y,den);lo,hi=np.quantile((w@t)/(w@n),[.025,.975]);assert n.min()>0
    print(f'{k:<28} {t.sum()/n.sum():+.7f} [{lo:+.7f},{hi:+.7f}] {sum(t>0):2}/25 positive')

assert v.shape==(14179,2,7) and np.isfinite(v).all()
a=b["x"][:,:25].reshape(-1,5,5)
err=abs(v[:,:,:2]-a[:,[2,1,4,3],0].reshape(-1,2,2)).max()
print(f["code"],f["gpu"],f["err"],"endpoint max AP error",err)
assert err<1e-12
np.testing.assert_allclose(v[:,:,1]-v[:,:,0],v[:,:,2:5].sum(2),atol=1e-12,rtol=0)
np.testing.assert_allclose(v[:,:,2],v[:,:,5:].mean(2),atol=1e-12,rtol=0)
for side,h in [("sketch",v[:,0]),("photo",v[:,1]),("contrast",v[:,1]-v[:,0])]:
    print(side)
    left,right,common,inter,order,first,last=h.T*50
    show("AP",right-left);show("shared",common);show("private",inter);show("change positive order",order)
    show("shared minus private",common-inter);show("common first",first);show("common last",last)
    show("private first",common+inter-last);show("private last",common+inter-first)

