from audit import *
rows=[['split','arm','ref','mAP','delta','lo','hi','wins','classes','gain','loss']];classes=[['split','class','arm','AP']]
for k in (0,1):
 z=np.load(A/f'ab593{k}.npz');y=z['y'];v=z['scores'][:,0].astype(float)*100;names=z['comb'];assert np.isfinite(v).all() and max(z['checks'])<2e-5
 b=np.load(A.parent/f'P581/ab592{k}.npz');d=np.load(A.parent/f'P574/terms{k}.npz')
 for ref in [b,d]:assert np.array_equal(y,ref['y']) and np.array_equal(z['idx'],ref['idx'])
 err=np.abs(v[:,5:]-100*b['scores'][:,0,:5]);edd=abs(v[:,0]-100*d['scores'][:,0,0]);print('drift',err.mean(0),edd.mean());assert err.mean()<.05 and edd.mean()<.05
 print(k+1,'degrees q,p',z['qangle'].mean(0),z['pangle'].mean(0),'map',np.round(v.mean(0),3))
 for j,name in enumerate(names):
  for c in np.unique(y):classes.append([k+1,c,name,v[y==c,j].mean()])
  for i in ([5*(j//5)]+([j+1]if j%5 in [1,3]else [])):
   row=[k+1,name,names[i],v[:,j].mean(),*ci(v[:,j]-v[:,i],y)];rows.append(row)
   if j<5:print(*row[1:3],np.round(row[4:7],3))
table(A/'ab593.csv',rows);table(A/'ab593-classes.csv',classes)
