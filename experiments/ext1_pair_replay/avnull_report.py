from pathlib import Path
import numpy as np,hashlib
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
assert sha(d/'avnull-plan.md')=='0db6a3a29a3dce484e38c95e1e30e5c7b5c2e0c164f293d2f782b1faab850b24'
z=np.load(d/'avnull.npz');x=z['x'];y=np.load(d/'word_collision.npz')['y'];assert x.shape==(14179,3,2,2)
assert sha(p.with_name('avnull.py'))==z['code'] and z['err']<1e-8
assert (x[:,:,:,1]==x[:,:1,:,1]).all();assert (x[:,:,:,0]<=x[:,:,:,1]).all() and (x>=0).all()
print(sha(d/'avnull.npz'),z['gpu'],z['err'],z['cache']);w=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000);passed=True
for l in range(2):
 a=x[:,:,l];m=a[:,0,1]>0;v=100*a[m,:,0]/a[m,:,1];c=y[m];print('tol',10.**(-3-l),'queries',m.sum(),'pairs',int(a[:,0,1].sum()))
 for h,t in zip(('E','uniform','matched Gram','E-uniform'),(*v.T,v[:,0]-v[:,1])):
    b=np.bincount(c,weights=t);d0=np.bincount(c);ci=np.quantile((w@b)/(w@d0),[.025,.975]);print(h,'%.6f [%.6f, %.6f]'%(t.mean(),*ci))
    if h=='E':passed=passed and ci[0]>50
print('gate',bool(passed))
