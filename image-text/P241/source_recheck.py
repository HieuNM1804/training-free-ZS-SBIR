from audit import *
from data236 import read as ref,T
rows=[['split','grouping','outcome','n','mean_d','lo','hi','npositive','nclasses','gain','loss']]
for k in (0,1):
 m,y,x=read(A/'pair241a'/str(k));names,yo,o,h,v,ids,top=ref(k);assert np.array_equal(y,yo);z=x[:,:,0];s=np.load(A.parent/'P236'/str(k)/'source.npz')['src'];n=np.bincount(s);sy=np.zeros(len(n),int);sy[s]=y
 for j in [0,1,4,7,8,10]:
  ok=h[:,j]&v;bad=(~h[:,j])&v;nc=np.bincount(s,ok);nb=np.bincount(s,bad);i=(nc>0)&(nb>0)
  for b,name in [(z[:,4]-z[:,3],'sketch'),(z[:,3]-z[:,1],'photo'),(z[:,5]-z[:,4],'delete'),(z[:,1],'AP_native'),(z[:,4],'AP_Route')]:
   d=np.bincount(s,b*ok)[i]/nc[i]-np.bincount(s,b*bad)[i]/nb[i];r=[k+1,T[j],name,i.sum(),*ci(d,sy[i])];rows.append(r)
   if j in [0,7,10]:print(*r[:4],np.round(r[4:7],2))
table(A/'source_recheck.csv',rows)
