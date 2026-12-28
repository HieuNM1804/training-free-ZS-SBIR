from audit import *
from itertools import permutations
# Verify the conditional permutation CDF on small vectors with ties.
rng=np.random.default_rng(42)
for n in range(2,8):
 for i in range(12):
  a,b=rng.integers(1,12,(2,n));peak=max(a*b);denom=np.arange(n,0,-1);blocked=(np.sort(a)[::-1,None]*b[None]>=peak).sum(1)
  prob=np.prod(np.maximum(denom-blocked,0)/denom)
  assert abs(prob-np.mean([max(a*np.array(q))<peak for q in permutations(b)]))<1.e-12
rows=[['ext','metric','queries','photos','mean','lo','hi','win_classes','classes','gain','loss']]
for k in [0,1]:
 a=np.load(A/f'terms{k}.npz');ref=np.load(A.parent/f'P560/terms{k}.npz');assert all(np.array_equal(a[n],ref[n]) for n in ['y','idx'])
 X=a['v'];assert np.array_equal(X[:,0],ref['v'][:,0,0]);sel=X[:,0]>0;Y=a['y'][sel];n,p,q=X[sel].T
 assert np.isfinite(q).all() and (q>=0).all() and (q<=1).all()
 for name,z in [('peak_win_pct',p),('permuted_win_pct',q),('paired_delta_pp',q-p)]:
  row=[k+1,name,len(Y),int(n.sum()),*ci(z*100,Y)];rows.append(row);print(row[:4],np.round(row[4:7],3),row[7:9]);
table(A/'conditional.csv',rows)
