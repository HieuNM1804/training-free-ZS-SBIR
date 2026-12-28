from audit import *
from data236 import read as ref,T
rows=[['split','grouping','rule','n','mAP','delta','lo','hi','classes_won','classes','up','down']]
for k in range(2):
 names,y,x,h,v,ids,top=ref(k);d=x[:,6:17,0]*100;z=np.load(A.parent/'P236'/str(k)/'source.npz');s=z['src'].astype(int);print('source',s.min(),s.max(),len(np.unique(s)));m=s<len(z['py']);assert np.all(y[m]==z['py'][s[m]])
 for label,key in [('source',s),('same_class',y),('same_first_word',ids[:,0,0]),('same_class_and_first_word',y.astype('i8')*40000+ids[:,0,0])]:
  _,g,n=np.unique(key,return_inverse=True,return_counts=True);idx=(n[g]>1)&m
  totals=np.stack([np.bincount(g,vv)for vv in d.T],1)[g]
  for rule,a in [('transferred',totals-d),('oracle_group',totals),('oracle_q',d)]:
   best=d[np.arange(len(d)),a.argmax(1)];row=[k+1,label,rule,int(idx.sum()),best[idx].mean(),*ci((best-d[:,0])[idx],y[idx])];rows.append(row);print(*row[:4],np.round(row[4:8],3))
table(A/'repeatability.csv',rows)
