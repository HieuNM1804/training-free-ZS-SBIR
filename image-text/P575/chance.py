from audit import *
rows=[['split','method','control','mAP','delta','lo','hi','wins','classes','gain','loss','p200','top1']];groups=[['split','class','arm','AP']]
for k in (0,1):
 z=np.load(A/f'd605{k}.npz');ref=np.load(A/f'd575{k}.npz');y=z['y'];v=z['scores'].astype('f8')*100
 assert all(np.array_equal(z[l],ref[l]) for l in ('idx','y','psha','qsha','ref'))
 assert np.isfinite(v).all() and np.max(z['checks'])<2e-5 and abs(v[:,0,0]-100*ref['scores'][:,0,0]).mean()<.01
 print(k+1,'stats',z['stats']);n=['DD','corrected','within','raw_order']
 for j,name in enumerate(n):
  for c in np.unique(y):groups.append([k+1,c,name,v[y==c,0,j].mean()])
  for b in ([0,2,3] if j==1 else [0]):
   row=[k+1,name,n[b],v[:,0,j].mean(),*ci(v[:,0,j]-v[:,0,b],y),*v[:,1:,j].mean(0)];rows.append(row);print(*row[:3],np.round(row[3:8],3))
table(A/'d605.csv',rows);table(A/'d605-classes.csv',groups)
