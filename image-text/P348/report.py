from audit import *
rows=[['split','group','n','name','other','both','expected','uniform_null','excess','L','H','votes','classes']]
for k in (0,1):
 a=np.load(A/f'{k}.npz');b=np.load(A.parent/f'P345/{k}.npz');p=a['pairs'];x=a['x'];assert np.array_equal(p,b['pairs']) and np.array_equal(a['y'],b['y']);i,j=np.unique(p[:,0],return_inverse=True);n=np.bincount(j);y=np.load(A.parent/f'P330/{k}.npz')['y'][i];assert np.isfinite(x).all() and (x[:,:,2]<=x[:,:,:2].min(2)).all() and (x>=0).all()
 for u,tag in enumerate(('new','rest')):
  v=np.stack([np.bincount(j,c)/n for c in x[:,u].T]);d=v[2]-v[3];row=[k+1,tag,len(i),*v.mean(1),*ci(d,y)[:5]];rows.append(row);print(*[round(t,3) if isinstance(t,float) else t for t in row])
table(A/'overlap.csv',rows)
