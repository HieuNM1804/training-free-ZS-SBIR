"""Paired comparison of the two fixed photo readouts without new tuning or cross-split selection."""
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parents[2]/'docs/results/ext1-pair-replay'
r=np.load(D/'native_support.npz');m=np.load(D/'role_survival.npz');t=np.load(D/'role_metricshift.npz');a=np.load(D/'refine_audit.npz')
y=r['g'][r['s']];n=np.bincount(y);assert np.array_equal(n,m['n']) and np.array_equal(n,t['n'])
assert a['ev']==r['ev']==t['ev']==m['ev'];assert n.sum()==14179 and len(r['g'])==17100
print(t['tags'])
B={str(k):x[:,0] for k,x in zip(t['tags'],t['sums'])}
B.update({k:np.bincount(y,weights=a[k][:,0]) for k in ('random','candidate','root')})
Z,M,_,H=m['sums'][:,:,0];np.testing.assert_allclose(Z,B['candidate'],atol=1e-5,rtol=0)
w=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
for name,V in [('z',Z),('survive',M),('midpoint',H)]:
 for k,v in B.items():
  u=V-v;lo,hi=np.quantile(100*(w@u)/(w@n),[.025,.975]);c=u*100/n
  print(name,k,'ref %.4f diff %.4f [%.4f,%.4f] median %.4f wins %d'%(100*v.sum()/n.sum(),100*u.sum()/n.sum(),lo,hi,np.median(c),sum(c>0)))
