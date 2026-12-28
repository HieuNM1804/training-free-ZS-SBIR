from audit import *
rows=[['split','a','b','delta','lo','hi','gain_classes','classes','up','down','hard','AP_loss','AP_gain']]
for k in [0,1]:
 p=A/'group262a'/str(k)
 if not (p/'checksums.json').exists():continue
 m,y,x=read(p);mm,yy,t=read(A.parent/'P260/grid260a'/str(k));assert np.array_equal(y,yy) and all(mm[f]==m[f] for f in ('model','gallery','psha','qsha'));assert abs(x[:,2,0]-t[:,3,0]).max()<.05
 v=np.column_stack([x[:,1:,0],t[:,[2,4],0]]);lbl=['Route','phase','sparse','random','stagger','interp','disjoint','full']
 for i,j in [(1,0),(1,2),(1,3),(1,4),(1,5),(1,6),(1,7),(4,2),(2,6)]:
  d=v[:,i]-v[:,j];z=[k+1,lbl[i],lbl[j],*ci(d,y),d[v[:,0]<20].mean(),sum(d< -20),sum(d>20)];rows.append(z); print(z[:3],np.round(z[3:6]+z[-3:],3))
if len(rows)>1:table(A/'pairs.csv',rows)
