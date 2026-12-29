from audit import *
from itertools import combinations
for stem in sys.argv[1:]:
 rows=[['ext','method','ref','mAP','delta','lo','hi','wins','classes','up','down','p200','first']];classes=[['split','arm','class_id','n','mAP']]
 for k in range(2):
  z=np.load(A/f'{stem}{k}.npz');ref=np.load(A/f'ab580{k}.npz');y=z['y'];v=z['scores'].astype('f8')*100
  assert all(np.array_equal(ref[j],z[j])for j in ('psha','qsha','idx','y')) and max(z['checks'])<2.e-5
  print('reproduce FP',abs(v[:,0,0]-100*ref['scores'][:,0,1]).max(),float(z['elapsed']),int(z['peak']))
  assert abs(v[:,0,0]-100*ref['scores'][:,0,1]).mean()<.001
  if 'peakerr' in z:print('reconstruction max error',float(z['peakerr']),'minimum coefficient',float(z['mincoeff']))
  arms=z['comb'];assert len(arms)==v.shape[2]
  for j,name in enumerate(arms):
   for i in np.unique(y):classes.append([k+1,name,i,(y==i).sum(),v[y==i,0,j].mean()])
   for b in [0]+(list(range(2,len(arms)))if j==1 else []):
    r=[k+1,name,arms[b],v[:,0,j].mean(),*ci(v[:,0,j]-v[:,0,b],y),*v[:,1:,j].mean(0)]
    rows.append(r);print(*r[:3],np.round(r[3:8],4))
 table(A/(stem+'.csv'),rows);table(A/(stem+'-classes.csv'),classes)
