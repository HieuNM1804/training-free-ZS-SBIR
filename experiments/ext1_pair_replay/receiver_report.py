"""Ext-1. Paired CIs, matched attention mass and class-centered dispersion."""
from pathlib import Path
import hashlib,numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
assert sha(d/'receiver-plan.md')=='3d212ce0f34507b895151ed8cc82fbd7a2e29364cc2a5bdda0421d565a316031'
f=np.load(d/'receiver.npz');v=f['x'].astype(float);m=f['mass'];E=f['energy']
a=np.load(d/'word_collision.npz');y=a['y'];assert f['evaluator']==a['evaluator']
assert f['code']==sha(p.with_name('receiver.py')) and f['err']<1e-5
assert v.shape==(14179,3,2) and np.isfinite(v).all()
assert m.shape==(14179,12) and m.min()>=0 and m.max()<=1+1e-6
ref=d.parent/'ext1-visual-error-audit/results'
for k in ('zero','recorded'):
    r=np.load(ref/(k+'.npz'));np.testing.assert_array_equal(r['class_id'],y)
    if k=='zero':np.testing.assert_allclose(v[:,0],r['ap_p'],atol=3e-7,rtol=0)
print(f['code'],f['gpu'],f['err'],sha(d/'receiver.npz'))
print('mass mean',m.astype(float).mean(),'by head',m.astype(float).mean(0))
print('F method control',v.mean(0)*100)
w=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
passed=v[:,1,0].mean()>=.7139
for key,b in [('F',v[:,0,0]),('historical',r['ap_p'][:,0]),('mass control',v[:,2,0])]:
    z=100*(v[:,1,0]-b);t=np.bincount(y,z);n=np.bincount(y)
    lo,hi=np.quantile((w@t)/(w@n),[.025,.975]);passed=passed and lo>0
    print(key,'%.6f [%.6f, %.6f] %d/25'%(z.mean(),lo,hi,(t>0).sum()))
common=E.mean((1,2));between=E.trace(axis1=1,axis2=2)/25-common
print('center energy',common,'relative',common/common[0]);print('between energy',between,'relative',between/between[0]);print('gate',bool(passed))
