from audit import *
from data236 import read as ref, words
voc=words();cases=[['split','group','n','D100','D90','loss_mAP','VRoute','upper_oracle','top200empty']]
for k in range(2):
 names,y,x,h,v,ids,top=ref(k);m,yy,z=read(A.parent/'P237'/'sensitivity237t'/str(k));assert np.array_equal(y,yy);targ=np.array([voc.index(s) if s in voc else -1 for s in names])[y];ok=(ids[:,0,0]==targ);d=x[:,6,0]*100;u=z[:,9,0];r=x[:,1,0]*100
 for name,i in [('all',y>=0),('top1',ok),('r2_10',h[:,0]&~ok),('miss',v&~h[:,0]),('OOV',~v)]:
  if not i.any():continue
  row=[k+1,name,i.sum(),d[i].mean(),u[i].mean(),((100-d)*i).mean(),r[i].mean(),np.maximum(u,r)[i].mean(),(x[i,6,4]==0).sum()];cases.append(row);print(*[round(vv,3) if isinstance(vv,float) else vv for vv in row])
table(A/'lexical_audit.csv',cases)
