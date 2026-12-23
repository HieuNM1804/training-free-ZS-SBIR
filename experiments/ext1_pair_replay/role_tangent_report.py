"""Test a single replacement and the effect of the orthogonality constraint."""
from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return sha256(f.read_bytes()).hexdigest()
assert sha(d/'role_tangent-plan.md')=='7011d02d75e9d6d6d11efd8be80602c0eb5e78cc5fc4c18d5118b127e637af03'
f=np.load(d/'role_tangent.npz');r=np.load(d/'native_support.npz')
for t,key in [('code','role_tangent'),('rb','role_boundary'),('nt','native_ties')]:assert f[t]==sha(p.with_name(key+'.py'))
assert f['axes']==sha(d/'redraw_contrast.npz') and f['ev']==np.load(d/'refine_measure.npz')['ev']
print(f['gpu'],f['code'],sha(d/'role_tangent.npz'))
X=100*f['x'];y=f['y'];assert X.shape==(14179,3,2) and np.isfinite(X).all()
np.testing.assert_array_equal(y,r['g'][r['s']]);n=np.bincount(y)
R=np.load(d/'radial.npz');F=np.load(d.parent/'ext1-visual-error-audit/results/zero.npz')
np.testing.assert_array_equal(F['class_id'],y);np.testing.assert_array_equal(R['y'],y)
W=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
print('CLS, Mq, tangent',X.mean(0))
for tag,v in [('CLS',X[:,0]),('Mq',X[:,1]),('fixed0',100*F['ap_p'].astype(float)),('R',100*R['a'][3].astype(float))]:
    a=np.bincount(y,weights=X[:,2,0]-v[:,0]);t=(W@a)/(W@n)
    print('tangent minus',tag,round(t[0],5),np.round(np.quantile(t[1:],[.025,.975]),5),(a>0).sum(),'/25')
