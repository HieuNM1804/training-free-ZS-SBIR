"""Clustered analysis of paired class, instance and baseline-error responses."""
import hashlib
from pathlib import Path
import numpy as np

D=Path(__file__).resolve().parents[2]/'docs/results/ext1-pair-replay'
f=np.load(D/'routing_class.npz');v=f['x'];y=np.load(D/'word_collision.npz')['y']
assert str(f['code'])==hashlib.sha256(Path(__file__).with_name('routing_class.py').read_bytes()).hexdigest()
assert v.shape==(14179,49) and np.isfinite(v).all()
a=v[:,:25].reshape(-1,5,5);b=v[:,25:].reshape(-1,4,6)
r=np.load(D/'routing_mirror.npz');assert str(r['evaluator'])==str(f['evaluator'])
np.testing.assert_allclose(a[:,:,[0,3,4]],r['x'][:,:,[4,8,9]],atol=3e-7,rtol=0)
assert (a[:,:,1]<=a[:,:,0]).all() and (a[:,:,2]>=0).all() and (a[:,:,2]<=1).all()
print(f['code'],f['gpu'],f['err'],'max AP error',abs(a[:,:,0]-r['x'][:,:,4]).max())
w=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
def show(k,v,den=np.ones(len(y))):
    t=np.bincount(y,v);n=np.bincount(y,den);lo,hi=np.quantile((w@t)/(w@n),[.025,.975]);assert n.min()>0
    print(f'{k:<30} {t.sum()/n.sum():+.7f} [{lo:+.7f},{hi:+.7f}] {sum(t>0):2}/25 positive')

print('baseline order')
show('source win %',100*a[:,0,2]);loss=1-a[:,0,0]
show('source AP points',100*a[:,0,1]);show('class AP points',100*a[:,0,0])
s=(a[:,1]-a[:,2])*50;p=(a[:,3]-a[:,4])*50
for name,t in [('sketch',s),('photo',p),('difference',p-s)]:
    print(name);show('AP',t[:,0]);show('source AP',t[:,1]);show('remaining AP',t[:,0]-t[:,1]);show('within-class win pp',t[:,2])
for mode,i in [('native',0),('unit',2)]:
    for side,h in [('sketch',b[:,i]),('photo',b[:,i+1]),('contrast',b[:,i+1]-b[:,i])]:
        print(mode,side)
        src,right,wrong,top,good,bad=h.T
        show('source vs same class',src-right);show('other positive vs top',right-top);show('other positive vs all neg',right-wrong)
        show('inversion true',good,loss);show('inversion false',bad,loss);show('inversion margin',good-bad,loss)
