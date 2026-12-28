from audit import *
from data236 import read as ref
rows=[['split','effect','group','n','delta','lo','hi','pos','classes','up','down','leave_min','leave_max']]
for k in range(2):
 p=A/'pair241a'/str(k)
 if not (p/'done.json').exists():continue
 m,y,x=read(p);names,yo,o,h,v,ids,top=ref(k);assert np.array_equal(y,yo);z=x[:,:,0];x[:,:,4:]/=100
 for t,d in [('native_vs_Route_sketch',z[:,3]-z[:,4]),('Route_vs_native_photo',z[:,3]-z[:,1]),('01_vs_11',z[:,5]-z[:,4]),('asymmetry',z[:,3]-z[:,2])]:
  for g,i in [('all',y>=0),('matched',h[:,0]),('miss',v&~h[:,0]),('oov',~v),('unique',~np.isin(np.array(names)[y],['scissors','tree','wheelchair','windmill']))]:
   loo=[d[i&(y!=a)].mean() for a in np.unique(y[i])];row=[k+1,t,g,int(i.sum()),*ci(d[i],y[i]),min(loo),max(loo)];rows.append(row)
   if g in ['all','miss']:print(k,t,g,np.round(row[4:7],3),np.round(row[-2:],3))
 print('AP change from ties',np.round(np.mean(x[:,:,3]-z,0),6))
 print('miss pairs strict (01-11)',x[v&~h[:,0],5,4:].mean(0))
if len(rows)>1:table(A/'conditional.csv',rows)
