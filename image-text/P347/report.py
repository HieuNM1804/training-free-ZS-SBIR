from audit import *
from itertools import permutations
rows=[['split','group','n','gain','L','H','win','classes']]
for k in (0,1):
 a=np.load(A.parent/f'P345/{k}.npz');b=np.load(A.parent/f'P346/{k}.npz');z=np.load(A.parent/f'P330/{k}.npz');assert np.array_equal(a['pairs'],b['pairs']);i,j=np.unique(a['pairs'][:,0],return_inverse=True);n=np.bincount(j);y=z['y'][i]
 def group(x):return np.stack([np.bincount(j,r)/n for r in x['ap'].astype(float)*100])
 x=group(a);v=group(b);assert np.array_equal(x[[0,4,3,7]],v[[0,7,8,15]])
 def stat(role,d):
  row=[k+1,role,len(y),*ci(d,y)[:5]];rows.append(row);print(*[round(t,3) if isinstance(t,float) else t for t in row])
 def effect(mask,off):
  d=0
  for order in permutations([1,2,4]):
   h=off
   for l in order:
    if mask==l:d+=(v[h|l]-v[h])/6
    h|=l
  return d
 d=effect(1,0)-effect(2,0);e=effect(1,8)-effect(2,8)
 stat('before',d);stat('after',e);stat('change',e-d);stat('new_interaction',effect(1,8)-effect(1,0));stat('name_rest',((x[5]-x[1]-x[4]+x[0])+(x[7]-x[3]-x[6]+x[2]))/2);stat('shared_rest',((x[6]-x[2]-x[4]+x[0])+(x[7]-x[3]-x[5]+x[1]))/2);stat('name_first',x[1]-x[0]);stat('name_last',x[7]-x[6]);stat('rest_first',x[4]-x[0]);stat('rest_last',x[7]-x[3])
table(A/'interactions.csv',rows)
