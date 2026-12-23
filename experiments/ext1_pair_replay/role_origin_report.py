from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return sha256(f.read_bytes()).hexdigest()
f=np.load(d/'role_origin.npz');A=f['a'];assert A.shape==(3,25,13) and np.isfinite(A).all()
assert sha(d/'role_origin-plan.md')=='7c35e06d44b9d1dd334b9456547ae15ff23b9d0cd40cd74fd981e0cc8d38e964'
for tag,stem in [('code','role_origin'),('win','role_winner_v2'),('rm','refine_measure')]:assert f[tag]==sha(p.with_name(stem+'.py'))
print(f['gpu'],f['code'],sha(d/'role_origin.npz'),'max residual',f['mx'],f['err'])
ref=np.load(d/'role_winner_v2.npz')['a'];np.testing.assert_allclose(A[:2,:,0],ref[:,[0,4]].T,atol=1e-8,rtol=0)
np.testing.assert_allclose(A[:,:,2:5].sum(2),A[:,:,1],atol=1e-8,rtol=0)
np.testing.assert_allclose(A[:,:,5:10].sum(2)+A[:,:,11],A[:,:,2],atol=1e-8,rtol=0)
prev=np.load(d/'role_allpairs.npz')['x'][:,0,1,0,13:16]
print('previous peak max error',abs(A[2,:,2:5]-prev).max(0))
print('weighted correlations min mean max',f['corr'].min(),f['corr'].mean(),f['corr'].max())
W=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
for tag,x in zip(('all','different','peak'),A):
 print(tag);z=W@x;v=z/z[:,:1];u=v[:,6:10].sum(1);c=np.c_[v,u,.5*u-v[:,6],v[:,6:9].sum(1)]
 for j,key in enumerate('mass logK sketch photo remaining prior outside class source redraw null error singleton visual half-minus-outside other-redraw'.split()):
  if j:print(key,round(c[0,j],6),np.round(np.quantile(c[1:,j],[.025,.975]),6))
