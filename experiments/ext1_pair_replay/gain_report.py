"""Bootstrap of margin sensitivity on fixed Ext-1 inversions, never an AP prediction."""
from pathlib import Path
import numpy as np,hashlib
here=Path(__file__).resolve();d=here.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
assert sha(d/'gain-plan.md')=='8403eed0f0f2ffb84736850a42a2861752f5a7dee8389d2734447153ae582851'
assert sha(d/'gain.npz')=='0c480e5895edf99ede83f04b0a53a427c859c0873a36a29c8c96a852a493b33a'
r=np.load(d/'gain.npz');x=r['x'];assert r['code']==sha(here.with_name('gain.py'))
assert r['ref']==sha(d/'basis.npz') and r['cache']==np.load(d/'basis.npz')['cache']
z=np.load(d.parent/'ext1-visual-error-audit/results/zero.npz');y=z['class_id']
e=abs(r['loss']+z['ap_p'][:,0]-1).max();print('max AP error',e,'tangent',r['err'].max(),'perfect',sum(r['loss']==0))
assert e<1e-6 and r['err'].max()<1e-7 and np.isfinite(x).all() and x.shape==(3,14179,2,3)
W=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
def boot(v):return (W@np.bincount(y,weights=v))/(W@np.bincount(y))
def show(label,t):print(label,'%.8f [%.8f, %.8f]'%(t[0],*np.quantile(t[1:],[.025,.975])))
for j,name in enumerate(('sketch','photo')):
    print(name);B,P,H=[boot(u) for u in x[0,:,j,:].T]
    for label,t in [('B',B),('proj',P),('root',H),('remaining',H-B),('2B-H',2*B-H),('B-Hadamard',B-boot(x[1,:,j,0])),('B-QR',B-boot(x[2,:,j,0]))]:show(label,t)
    if H.min()>0:show('ratio',B/H)
