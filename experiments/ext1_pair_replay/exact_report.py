"""Same-pair concentration checks with source-swapped photo controls."""
from pathlib import Path
import numpy as np,hashlib
src=Path(__file__).resolve();d=src.parents[2]/'docs/results/ext1-pair-replay'
sha=lambda f:hashlib.sha256(src.with_name(f).read_bytes()).hexdigest()
p=np.load(d/'exact.npz');ref=np.load(d/'rank-diagnostic.npz');t=p['table']
assert str(p['code'])==sha('exact.py') and str(p['helper'])==str(ref['code'])==sha('rank_diagnostic.py')
assert t.shape==(25,5,5,2,5) and np.isfinite(t).all() and p['err'].max()<1e-6
assert all(p[k]==ref[k] for k in ('q','g'))
np.testing.assert_allclose(t[:,0,:,0,0],ref['table'][:,:,0],atol=1e-8)
np.testing.assert_allclose(t[:,0,:,0,1],ref['table'][:,:,2]-ref['table'][:,:,1],atol=2e-6)
for j,k in [(0,4),(1,2),(1,3)]:np.testing.assert_allclose(t[:,j].sum(1),t[:,k].sum(1),atol=1e-7)
boot=np.random.default_rng(42).multinomial(25,np.full(25,1/25),5000)
W=np.vstack([np.ones((1,25)),boot,1-np.eye(25)])
def fmt(v):
    lo,hi=np.quantile(v[1:5001],[.025,.975]);loo=v[-25:]
    return f'{v[0]:+.5f} [{lo:+.5f}, {hi:+.5f}] omit [{loo.min():+.5f}, {loo.max():+.5f}]'
for m in [0,1]:
    print('all' if m==0 else 'gap <=0.001')
    effects=[]
    for i,key in enumerate(['original','old grouping','regrouped','other source h','other source n']):
        z=t[:,i,:,m];w=W@z[:,:4,0]; assert (w>0).all()
        a,b,c,e=((W@z[:,:4,1])/w).T
        photo=(c+e-a-b)/2;redraw=(b+c-a-e)/2;effects.append(photo)
        print(key,'coverage',z[:,:,0].sum()/t[:,i,:,0,0].sum(),'reassigned',z[:,:,4].sum()/z[:,:,0].sum())
        print('D',np.round([a[0],b[0],c[0],e[0]],5),'photo',fmt(photo),'redraw',fmt(redraw))
    print('source advantage h',fmt(effects[2]-effects[3]));print('source advantage n',fmt(effects[0]-effects[4]))
