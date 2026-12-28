from audit import *
rows=[['split','group','n','route','native','best','strongest_wrong','gap','lo','hi','wins','C','up','down','wrong_gt','share_wrong_gt','mean_other','names']]
for k in [0,1]:
 p=A/'specific264a'/str(k);m,y,x=read(p);a,b,z=read(A.parent/'P241'/'pair241a'/str(k));j=np.array(m['indices']);assert np.array_equal(y,b[j]) and a['psha']==m['psha'];r=np.arange(len(y));K=len(m['names']);native=z[j,1,0];visual=z[j,0,0];route=x[:,1,0];ap=np.concatenate([np.load(p/f)['alt'] for f,_ in json.loads((p/'checksums.json').read_text())])[...,0].max(2).astype(float)*100;win=ap[r,y];oth=np.where(y[:,None]==np.arange(K),-1.,ap).max(1);u=(ap.sum(1)-win)/(K-1)
 def low(v):
  g=np.zeros(len(y),bool)
  for i in range(K):
   ix=r[y==i];g[ix[np.argsort(v[ix],kind='stable')[:10]]]=True
  return g
 for name,g in [('all',y>=0),('hard',route<20),('native20',native<20),('visual25',low(visual)),('other75',~low(visual)),('native25',low(native)),('rest',~low(native))]:
  row=[k+1,name,g.sum(),route[g].mean(),native[g].mean(),win[g].mean(),oth[g].mean(),*ci((win-oth)[g],y[g]),int((win[g]<oth[g]).sum()),(win[g]<oth[g]).mean(),u[g].mean(),len(np.unique(y[g]))]; rows.append(row);print(k+1,name,np.round(row[2:10]+row[-3:],2))
table(A/'selection.csv',rows)
