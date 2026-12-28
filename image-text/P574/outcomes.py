from audit import A,ci,np,table
rows=[['split','contrast','mean','lo','hi','win','classes','gain','loss']]
for k in (0,1):
 with np.load(A/f'terms{k}.npz') as z:
  a=z['scores'].astype('f8')*100;y=z['y'];print('max check drift',z['checks'].max())
 ap,prec,first=(a[:,:,1]-a[:,:,0]).T
 for name,v in [('AP',ap),('p200',prec),('first',first),('AP when first fixed',ap*(first>0)),('AP when first broken',ap*(first<0)),('AP both first correct',ap*(a[:,2,0]>0)*(a[:,2,1]>0)),('AP both first wrong',ap*(a[:,2,0]==0)*(a[:,2,1]==0))]:
  x=ci(v,y);rows.append([k+1,name,*x]);print(k+1,name,np.round(x[:3],3))
 assert abs(sum(t[2] for t in rows[-4:])-ap.mean())<1e-9
 print('first fixed/broken',sum(first>0),sum(first<0))
table(A/'outcomes.csv',rows)
