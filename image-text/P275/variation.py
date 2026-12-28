from audit import *
rows=[['split','group','n','cv_content','median_ratio','cv_ratio','base','local','difference','lo','hi','won','classes','gain','damage','pair_err']]
for k in [0,1]:
 p=A/'pos275a'/str(k)
 if not(p/'checksums.json').exists():continue
 m,y,x=read(p);z=np.concatenate([np.load(p/f)['diags']for f,h in json.loads((p/'checksums.json').read_text())]);assert z.shape==(len(x),3) and np.isfinite(z).all()
 med=np.array([np.median(z[y==c,2]) for c in np.unique(y)])[y];hi=z[:,2]>med;delta=x[:,2,0]-x[:,1,0]
 for name,g in [('all',y>=0),('low',~hi),('high',hi)]+[(n,y==j)for j,n in enumerate(m['names'])]:
  if not g.any():continue
  rows.append([k+1,name,int(g.sum()),*z[g].mean(0),*x[g,1:3,0].mean(0),*ci(delta[g],y[g]),np.mean(abs(x[g,2,0]-x[g,6,0]))])
if len(rows)>1:table(A/'position.csv',rows)
