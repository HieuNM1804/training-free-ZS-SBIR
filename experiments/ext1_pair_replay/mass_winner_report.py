"""Source-balanced transition audit. References never enter retrieval."""
from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
f=np.load(d/'mass_winner.npz');a=np.load(d/'mass_schur.npz');b=np.load(d/'mass_path.npz')
assert f['code']==sha256(p.with_name('mass_winner.py').read_bytes()).hexdigest()
for k in ['cache','source','evaluator']: assert f[k]==a[k]==b[k]
x=f['x'];T=f['trans'];w=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
assert x.shape==(25,2,5) and T.shape==(25,3,3) and T.min()>=0 and (x[:,:,0]>0).all()
print(f['code'],f['gpu'],sha256((d/'mass_winner.npz').read_bytes()).hexdigest())
for i,(obj,j) in enumerate([(a,1),(b,5)]):
    np.testing.assert_allclose(f['ap'][:,i],obj['ap'][:,j],atol=3e-7,rtol=0)
    r=obj['x'][:,1,j];q=r[:,1];h=r[:,2]
    np.testing.assert_allclose(T.sum(2-i),np.stack([h,2*(q-h),1-2*q+h],1),atol=1e-10,rtol=0)
np.testing.assert_allclose(x[:,:,0],T[:,[0,1],[1,0]],atol=1e-10,rtol=0)
print('rows B columns C, right collision swap percent',T.mean(0)*100)
def report(k,t,n):
    lo,hi=np.quantile(100*(w@t)/(w@n),[.025,.975]);print('%s %.6f [%.6f, %.6f]'%(k,100*t.sum()/n.sum(),lo,hi))
report('net from both correct',T[:,0,1]-T[:,1,0],np.ones(25))
report('net from swap',T[:,2,1]-T[:,1,2],np.ones(25))
for i,lab in enumerate(['new collision','resolved collision']):
    print(lab);n=x[:,i,0]
    for j,k in [(1,'within'),(3,'other')]:
        B=x[:,i,j];C=x[:,i,j+1];report(k+' B',B,n);report(k+' C',C,n);report(k+' delta',C-B,n)
    report('within minus other delta',(x[:,i,2]-x[:,i,1])-(x[:,i,4]-x[:,i,3]),n)
