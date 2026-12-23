from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return sha256(f.read_bytes()).hexdigest()
f=np.load(d/'role_holdout.npz');A=f['a'];assert A.shape==(25,10) and np.isfinite(A).all()
assert sha(d/'role_holdout-plan.md')=='8b801e912c1847ffb519915242319d00f029a2909a669431e552d1947ab86366'
for tag,stem in [('code','role_holdout'),('rm','refine_measure')]:assert f[tag]==sha(p.with_name(stem+'.py'))
print(f['gpu'],f['code'],sha(d/'role_holdout.npz'),'max sampled error',f['err'])
ref=np.load(d/'role_origin.npz')['a'][0];np.testing.assert_allclose(A[:,0],ref[:,0]-ref[:,12],atol=1e-8,rtol=0)
for j in (2,6):np.testing.assert_allclose(A[:,j]-A[:,1],A[:,j+1]+A[:,j+2],atol=1e-9,rtol=0)
W=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
def stat(tag,x):
 t=(W@x)/(W@A[:,0]);print(tag,round(t[0],6),np.round(np.quantile(t[1:],[.025,.975]),6),int((x>0).sum()))
print('fraction of total loss',A[:,0].sum()/ref[:,0].sum())
for j,key in enumerate('mass anchor peer frozen-delta KL still-negative other frozen-delta-other KL-other still-negative-other'.split()):
 if j:stat(key,A[:,j])
for j,key in [(2,'margin'),(3,'frozen'),(4,'KL')]:stat('peer minus other '+key,A[:,j]-A[:,j+4])
