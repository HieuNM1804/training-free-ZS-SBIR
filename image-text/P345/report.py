from audit import *
from itertools import permutations
rows=[['split','n','a','b','gap','group','effect','L','H','share','excess','lo','hi','over_all']]
for k in (0,1):
 z=np.load(A/f'{k}.npz');b=np.load(A.parent/f'P330/{k}.npz');pairs=z['pairs'];i,j=pairs[:,:2].T;y=b['y'];x=z['ap'].astype('f8')*100
 assert np.array_equal(pairs,np.load(A.parent/f'P343/{k}.npz')['pairs']) and np.array_equal(y[i],z['y']) and (y[i]==y[j]).all()
 drift=abs(z['ap'][[0,7]]-b['ap'][0,np.stack([i,j])]);print('max drift',drift.max(1));assert not drift.any() and np.isfinite(x).all()
 n=np.bincount(i,minlength=len(y));g=n>0;v=np.stack([np.bincount(i,row,minlength=len(y))[g]/n[g] for row in x]);gap=v[7]-v[0];t=np.zeros((3,g.sum()))
 for order in permutations(range(3)):
  h=0
  for j in order:
   f=h|1<<j;t[j]+=(v[f]-v[h])/6;h=f
 assert np.allclose(t.sum(0),gap)
 for tag,c in zip(('name','shared','rest'),t):
  row=[k+1,g.sum(),v[0].mean(),v[7].mean(),gap.mean(),tag,*ci(c,y[g])[:3],100*c.mean()/gap.mean(),*ci(c-gap/2,y[g])[:3],c.sum()/len(y)];rows.append(row);print(*[round(a,3) if isinstance(a,float) else a for a in row])
table(A/'effect.csv',rows)
