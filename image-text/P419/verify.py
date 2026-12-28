from audit import *
rows=[['split','N','permutation','changed_set','changed_first','changes_on_pairs','top1_change_on_pairs']]
for k in (0,1):
 q,l,z=[np.load(A.parent/f'P{p}/{k}.npz')for p in (301,376,419)];h=q['h'];b=z['h'].astype(int);y=l['y'];r=l['ranks'];w=q['w'][y];n=len(h);deep=(r>512).all(1);low=(r>32).all(1)
 assert np.array_equal(l['y'],q['y']) and np.array_equal(w,l['w']) and np.array_equal(np.sort(h),np.sort(b))
 ids={};paired=np.zeros(n,dtype=bool)
 for i in np.flatnonzero(low):ids.setdefault((int(h[i,0]),bool(deep[i])),[]).append(i)
 for group in ids.values():
  for i in group:
   paired[i]=any(y[i]!=y[j] and w[i] not in h[j] and w[j] not in h[i] for j in group)
 assert paired.sum()==[1733,1970][k]
 diff=(h!=b).any(1);first=h[:,0]!=b[:,0];rows.append([k+1,n,diff.sum(),0,first.sum(),(paired&diff).sum(),(paired&first).sum()]);print('verification',rows[-1])
table(A/'verification.csv',rows)
