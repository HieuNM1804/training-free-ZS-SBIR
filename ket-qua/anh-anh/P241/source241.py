from audit import *
from data236 import read as ref
rows=[['split','test','n','mean_d','lo','hi','npositive','nclasses','gain','loss']]
for k in (0,1):
 m,y,x=read(A/'pair241a'/str(k));names,yo,o,h,v,ids,top=ref(k);assert np.array_equal(y,yo);z=x[:,:,0];s=np.load(A.parent/'P236'/str(k)/'source.npz')['src'];a=np.bincount(s);keep=(a[s]>1)&v
 for b,n in [(z[:,4]-z[:,3],'Route_at_sketch'),(z[:,3]-z[:,1],'Route_at_photo'),(z[:,5]-z[:,4],'no_CLS'),(z[:,4],'AP_Route'),(z[:,3],'AP_native_sketch')]:
  pair=[int(g) for g in np.unique(s[keep]) if 0<h[s==g,0].sum()<(s==g).sum()];ii=np.isin(s,pair)&keep;d=np.array([b[(s==g)&h[:,0]].mean()-b[(s==g)&~h[:,0]].mean() for g in pair]);cls=[y[s==g][0] for g in pair];r=[k+1,n,len(pair),*ci(d,np.array(cls))];rows.append(r);print(*r[:3],np.round(r[3:6],3))
table(A/'same_photo.csv',rows)
