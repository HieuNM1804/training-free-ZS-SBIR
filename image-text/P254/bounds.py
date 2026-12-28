from audit import *
rows=[['split','choices','hindsight','lo','hi','oracle_gain','low50','loss_low50','up_10','down_10']]
for k in range(2):
 p=A/'nested254a'/str(k)
 if not (p/'checksums.json').exists():continue
 m,y,x=read(p);v=x[:,:,0];b=v[:,1]
 for ix in [[1,2],[1,2,3,4]]:
  z=v[:,ix].max(1);d=v[:,2]-b;row=[k+1,len(ix),*ci(z,y)[:3],(z-b).mean(),(z<50).sum(),((100-z)*(z<50)).mean(),(d>10).sum(),(d< -10).sum()];rows.append(row);print(k,ix,np.round(row[2:],3))
table(A/'support_bounds.csv',rows)
