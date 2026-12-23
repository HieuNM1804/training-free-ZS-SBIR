"""All-pair negative control using two disjoint reference sources."""
from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
f=np.load(d/'mass_agree.npz');a=np.load(d/'mass_winner.npz');x=f['x']
assert f['code']==sha256(p.with_name('mass_agree.py').read_bytes()).hexdigest()
for k in ['cache','source','evaluator']: assert f[k]==a[k]
assert x.shape==(25,2,4950,5) and x.min()>=-1e-12 and x.max()<=1+1e-12
np.testing.assert_allclose(f['ap'],a['ap'],rtol=0,atol=3e-7)
T=a['trans'];m=x.mean(2)
np.testing.assert_allclose(m[:,:,0],np.stack([T[:,1,:].sum(1),T[:,:,1].sum(1)],1),rtol=0,atol=1e-10)
print(f['code'],f['gpu'],sha256((d/'mass_agree.npz').read_bytes()).hexdigest());print('B C means %',m.mean(0)*100)
w=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
def report(k,t):
    lo,hi=np.quantile(100*(w@t)/25,[.025,.975]);print('%s %+.6f [%+.6f, %+.6f] positive %d/25'%(k,100*t.mean(),lo,hi,sum(t>0)));return lo>0
z=(m[:,1]-m[:,0]).T
report('target pair',z[0]);checks=[]
for j,name in [(1,'reference pair'),(2,'target with reference')]:
    checks.append(report(name+' same',z[j]));report(name+' other',z[j+2]);checks.append(report(name+' contrast',z[j]-z[j+2]))
print('checks',list(map(bool,checks)),'gate',all(checks))
