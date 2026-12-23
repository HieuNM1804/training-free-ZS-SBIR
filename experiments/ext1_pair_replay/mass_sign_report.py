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
x=read('mass_sign');v=np.load(d/'mass_sign.npz');ap=v['ap'].astype(float);r=np.load(d/'mass_path.npz');e=v['events']
assert x.shape==(25,2,3,4) and ap.shape==(14179,3,2) and e.shape==(25,4)
assert all(np.isfinite(a).all() for a in (x,ap,e)) and v['err']<2e-6
np.testing.assert_array_equal(v['sizes'],r['sizes'])
np.testing.assert_allclose(x[:,:,:2],r['x'][:,:,[3,4]],atol=1e-10,rtol=0)
np.testing.assert_allclose(ap[:,:2],r['ap'][:,[3,4]],atol=3e-7,rtol=0)
np.testing.assert_allclose(e[:,2]-e[:,0],x[:,1,1,1]-x[:,1,0,1],atol=1e-10,rtol=0)
print('err',v['err']);print('F2 raw positive, mAP and P@100',ap.mean(0)*100)
def show(label,t,n=np.ones(25)):
    lo,hi=np.quantile(100*(w@t)/(w@n),[.025,.975]);print('%s %+.6f [%+.6f,%+.6f] %d/25'%(label,100*t.sum()/n.sum(),lo,hi,sum(t>0)));return lo
show('AP positive vs raw',np.bincount(y,ap[:,2,0]-ap[:,1,0]),np.bincount(y))
passed=True
for j,k in [(1,'one way'),(0,'paired rank')]:
    a,b,c=x[:,1,:,j].T
    print(k,'means',100*x[:,1,:,j].mean(0));show(k+' recovered',c-b)
    lo=show(k+' excess over half',c-(a+b)/2);passed=passed and lo>0
show('restore among new errors',e[:,1],e[:,0]);show('lose among new wins',e[:,3],e[:,2]);print('gate',bool(passed))
