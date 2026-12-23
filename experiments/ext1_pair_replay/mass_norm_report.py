"""Ext-1. Predict changed preference on all pairs, without changing retrieval."""
from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
f=np.load(d/'mass_self.npz');g=np.load(d/'mass_vote.npz');meta=np.load(d/'word_collision.npz')
assert f['code']==sha256(p.with_name('mass_self.py').read_bytes()).hexdigest()
for key in ['source','evaluator']:assert f[key]==g[key]
assert f['x'].shape==(17100,2) and np.isfinite(f['x']).all()
h=np.diff(f['x'].astype(float),axis=1).ravel();src=meta['src'];lab=meta['gl'][src]
i,n,j,m,r,_=g['x'].transpose(3,0,1,2);c=i/n+j/m-1
f0=np.load(d/'mass_norm.npz');X=f0['x']
assert f0['code']==sha256(p.with_name('mass_norm.py').read_bytes()).hexdigest()
for key in ['cache','source','evaluator']:assert f0[key]==f[key]
assert X.shape==(17100,4,2) and np.isfinite(X).all() and (X[:,:,1]>0).all()
np.testing.assert_allclose(X[:,0,0],X[:,1,0],rtol=1e-10,atol=1e-12)
np.testing.assert_allclose(X[:,2:,0]/X[:,2:,1],f['x'],rtol=0,atol=2e-6)
print(f0['code'],f0['gpu'],sha256((d/'mass_norm.npz').read_bytes()).hexdigest())
print('raw max relative numerator error',np.max(abs(X[:,0,0]/X[:,1,0]-1)))
print('raw denominator increases',sum(X[:,1,1]>X[:,0,1]))
N0,N1=X[:,2:,0].T;R0,R1=1/X[:,2:,1].T
ids=np.stack([np.unique(src[lab==k]) for k in range(25)]);l,t=np.triu_indices(100,1);L,H=ids[:,l],ids[:,t]
w=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000);passed=True
for name,A,B in [('num first',R0,N1),('norm first',R1,N0),('mean',(R0+R1)/2,(N1+N0)/2)]:
    num=A*(N1-N0);den=B*(R1-R0);np.testing.assert_allclose(num+den,N1*R1-N0*R0,rtol=0,atol=1e-12)
    u=np.sign(den[L]-den[H]);a=np.sign(num[L]-num[H]);keep=a*u<0
    print(name,'opposite',keep.sum(),round(keep.mean()*100,4),'pct');assert keep.sum(1).min()>0
    passed=passed and keep.mean()>=.1
    for lab0,v in [('two sources',c),('outside',r)]:
        z=50*(u*keep*(v[:,1]-v[:,0])).sum(1)/keep.sum(1)
        lo,hi=np.quantile(w@z/25,[.025,.975]);print(lab0,'%.6f [%.6f,%.6f] positive %d/25'%(z.mean(),lo,hi,sum(z>0)))
        passed=passed and lo>0
print('gate',bool(passed))
