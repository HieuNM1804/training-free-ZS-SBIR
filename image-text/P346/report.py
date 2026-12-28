from audit import *
from itertools import permutations
rows=[['split','n','group','effect','L','H','overall','given_hard','given_other']]
for k in (0,1):
 z=np.load(A/f'{k}.npz');b=np.load(A.parent/f'P345/{k}.npz');x=z['ap'].astype('f8')*100;y=z['y'];pairs=z['pairs'];assert np.array_equal(pairs,b['pairs']) and np.array_equal(y,b['y']) and np.isfinite(x).all()
 drift=abs(z['ap'][[0,7,8,15]]-b['ap'][[0,4,3,7]]);print('max drift',drift.max(1));assert not drift.any()
 i,j=np.unique(pairs[:,0],return_inverse=True);n=np.bincount(j);v=np.stack([np.bincount(j,t)/n for t in x]);ref=np.load(A.parent/f'P330/{k}.npz')['y'];y=ref[i];t=np.zeros((2,3,len(i)))
 for a in range(2):
  for order in permutations(range(3)):
   h=8*a
   for l in order:
    f=h|1<<l;t[a,l]+=(v[f]-v[h])/6;h=f
  assert np.allclose(t[a].sum(0),v[8*a+7]-v[8*a])
 for tag,c in zip(('new','lose','outside','new_minus_lose'),[t[:,0],t[:,1],t[:,2],t[:,0]-t[:,1]]):
  d=c.mean(0);row=[k+1,len(i),tag,*ci(d,y)[:3],d.sum()/len(ref),*c.mean(1)];rows.append(row);print(*[round(t,3) if isinstance(t,float) else t for t in row])
table(A/'effect.csv',rows)
