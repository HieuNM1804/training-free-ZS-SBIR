"""Replay and bound descriptive attribution using the saved endpoints."""
from pathlib import Path
from itertools import permutations
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
sha=lambda f:sha256(f.read_bytes()).hexdigest()
m=np.load(d/'mass.npz');y=m['y'];w=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
F=np.load(d.parent/'ext1-visual-error-audit/results/zero.npz')['ap_p'][:,0]
G=1-np.load(d/'gram_common.npz')['x'][2].sum(1);M=m['ap'][:,0,0]
def read(stem):
    f=np.load(d/(stem+'.npz'))
    for key,name in [('code',stem),('bl','ref_bilinear'),('source','mass'),('score','avnull')]:
        assert f[key]==sha(p.with_name(name+'.py')),key
    assert f['cache']==m['cache'] and f['evaluator']==m['evaluator']
    print(stem,f['gpu'],f['code'],sha(d/(stem+'.npz')))
    return f['x']
def show(key,z):
    t=np.bincount(y,z*100);n=np.bincount(y);lo,hi=np.quantile((w@t)/(w@n),[.025,.975])
    print('%s %+.6f [%+.6f,%+.6f] positive %d/25'%(key,100*z.mean(),lo,hi,sum(t>0)));return lo
v=read('mass_switch');assert v.shape==(14179,4,9)
for i,label in enumerate(['F rank','F score','Gram rank','Gram score']):
    base=F if i<2 else G
    a,b,c,h,u,l,r,w0,w1=v[:,i].T
    np.testing.assert_allclose(a,base,atol=3e-7,rtol=0);np.testing.assert_allclose(b,M,atol=3e-7,rtol=0)
    np.testing.assert_allclose(b-a,c+h+u,atol=1e-12,rtol=0)
    np.testing.assert_allclose(c,(l+r)*.5,atol=1e-12,rtol=0)
    print(label,'endpoint max abs error',max(abs(a-base).max(),abs(b-M).max()))
    for k,z in [('net',b-a),('shared',c),('private',h),('order',u),('within-class win',w1-w0)]:show(k,z)

def decompose(x):
    effects=[]
    for perm in permutations(range(3)):
        state=0;delta=np.zeros_like(x[:,:3])
        for j in perm:
            nxt=state|(1<<j);delta[:,j]=x[:,nxt]-x[:,state];state=nxt
        np.testing.assert_allclose(delta.sum(1),x[:,7]-x[:,0],atol=1e-12,rtol=0)
        effects.append(delta)
    return np.stack(effects)

z=read('mass_bounded');assert z.shape==(14179,4,10) and np.isfinite(z).all()
assert z.min()>=0 and z.max()<=1+1e-12
np.testing.assert_allclose(z[:,:,[0,7,8,9]],v[:,:,[0,1,7,8]],atol=1e-12,rtol=0)
passed=True;instance=True
for i,label in enumerate(['F rank','F score','Gram rank','Gram score']):
    print('bounded',label)
    e=decompose(z[:,i]);means=e.mean(1)*100
    for j,key in enumerate(['common','private','order']):
        lo=show(key,e[:,:,j].mean(0));print('permutation range %.6f %.6f'%(means[:,j].min(),means[:,j].max()))
        if j==1:passed=passed and lo>0
    ci=show('within-class win',z[:,i,9]-z[:,i,8]);instance=instance and ci>0
    show('private last, order fixed at target',z[:,i,7]-z[:,i,5]);show('private first',z[:,i,2]-z[:,i,0])
print('private gate',bool(passed),'source gate',bool(instance))
