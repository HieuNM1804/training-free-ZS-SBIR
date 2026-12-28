from audit import *
rows=[['split','version','metric','box','scaled','delta','lo','hi','won','classes','up','down','gt01','maxabs']]
for k in range(2):
 m,y,x=read(A/'nested254a'/str(k));
 for label,l in [('kd',0),('raw',3),('ties',2)]:
  a=x[:,2,l];b=x[:,5,l];d=b-a;r=[k+1,'query',label,a.mean(),b.mean(),*ci(d,y),sum(abs(d)>.1),max(abs(d))];rows.append(r);print(r[:3],np.round(r[3:8],6),np.round(r[-2:],4))
table(A/'query_rounding.csv',rows)
for k in range(2):
 m,y,x=read(A/'nested254a'/str(k));print('photo only',k+1,np.round(ci(x[:,3,0]-x[:,5,0],y)[:3],4))
