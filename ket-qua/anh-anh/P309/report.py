from audit import *
rows=[['split','group','ref','n','valid','delta_cos','lo','hi','won','classes']]
for k in [0,1]:
 a=np.load(A/f'{k}.npz');y=a['y'];r=a['r'];d=a['d']
 for tag,g in [('all',r!=0),('out',r>32),('tail',r>512),('in',(r>0)&(r<=32)),('missing',r<0)]:
  for j,ref in enumerate(['true','different','stable_true','stable_different']):
   ok=g&np.isfinite(d[:,j]);row=[k+1,tag,ref,g.sum(),ok.sum(),*ci(d[ok,j],y[ok])[:5]];rows.append(row)
   if tag in ('tail','all'):print(k+1,tag,ref,np.round(row[3:],5))
table(A/'geometry.csv',rows)
