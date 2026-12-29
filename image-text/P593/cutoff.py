from audit import *
rows=[['split','effect','cut','delta','lo','hi','wins','classes','up','down','minLOO','maxLOO']]
for k in (0,1):
 z=np.load(A/f'ab595{k}.npz');y=z['y'];assert np.all(np.bincount(y)==40)
 a,b=[z[n][:,0].astype(float)*100 for n in (['scores','other'] if k==0 else ['other','scores'])]
 for j,side in [(1,'q'),(2,'p'),(3,'both')]:
  d=a[:,j]-a[:,0];e=b[:,j]-b[:,0]
  for cut,v in [('all',d),('200',e),('200 - all',e-d)]:
   loo=[v[y!=i].mean() for i in np.unique(y)];means=[v[y==i].mean() for i in np.unique(y)];rows.append([k+1,side,cut,*ci(v,y),min(loo),max(loo)])
   print(k+1,side,cut,np.round(rows[-1][3:7]+rows[-1][-2:],3),'worst ids',np.argsort(means)[:3],np.round(np.sort(means)[:3],1))
table(A/'cutoff.csv',rows)
