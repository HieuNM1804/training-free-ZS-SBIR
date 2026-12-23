from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return sha256(f.read_bytes()).hexdigest()
def data(t):return np.load(d/(t+'.npz'))
a=data('role_preference');r=data('native_support');b=data('refine_audit');v=data('radial')
assert sha(d/'role_preference-plan.md')=='58a77e83d2566a5abfc3955b67676a2d68c034aa3ef5b47839ea080fd5cb8b65'
for k,t in [('code','role_preference'),('rm','refine_measure'),('pv','paired_rivals')]:assert a[k]==sha(p.with_name(t+'.py'))
print(a['gpu'],a['code'],sha(d/'role_preference.npz'))
X=a['x'];ap=a['ap'];assert X.shape==(7,25,6) and (X>=0).all() and (X<=1).all()
np.testing.assert_allclose(X[:,:,:3].sum(-1),1,atol=1e-10)
np.testing.assert_allclose(X[:,:,0]+.5*X[:,:,1],X[:,:,5],atol=1e-10)
np.testing.assert_array_equal(a['names'],['CLS','fixed','R','B1','W0','h','z'])
F=np.load(d.parent/'ext1-visual-error-audit/results/zero.npz')
ref=[data('role_tangent')['x'][:,0],F['ap_p'],v['a'][3],r['B'],r['W'],b['root'],b['candidate']]
print('diff',100*(ap-np.stack([z[:,:2].astype(float).mean(0) for z in ref])))
for i,k in enumerate(a['names']):
 A,B,C,D,E,U=X[i].mean(0);print(k,np.round(100*np.array([*ap[i],A,B,C,D/B,E/B,U]),5))
 np.testing.assert_allclose(ap[i],ref[i][:,:2].astype(float).mean(0),rtol=0,atol=1e-6)
for i,k in [(4,'W'),(5,'root'),(6,'candidate')]:
 t=b[k];np.testing.assert_allclose(X[i,:,5].mean(),np.average((t[:,4]+.5*t[:,5])/99,weights=1/np.bincount(r['s'])[r['s']]),atol=1e-10)
W=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
def stat(k,u):
 t=W@u*4;print(k,round(t[0],5),np.round(np.quantile(t[1:],[.025,.975]),5),int((u>0).sum()))
for i in [2,4,5]:
 A,B,C,D,E,U=(X[6]-X[i]).T
 print('z minus',a['names'][i]);stat('acc',U);stat('same/2',B/2);stat('both wrong',C);stat('contrast',B/2-C)
