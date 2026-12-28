from audit import *
from data236 import read as ref,words
rows=[['split','arm','head','cases','gain','drop','dMAP','CI_lo','CI_hi','better','num','up','down','dP','tiechange','moved100','moved200']]
for k in range(2):
 m,y,x=read(A/'cls238d'/str(k));names,yo,o,h,v,ids,top=ref(k);assert np.array_equal(y,yo)
 for j in [1,5,9,13]:
  d=x[:,j+2,0]-x[:,j,0];t=x[:,j+2,2]-x[:,j,2];p=x[:,j+2,1]-x[:,j,1]
  for g,i in [('all',y>=0),('matched',h[:,0]),('miss',v&~h[:,0]),('lowtie',x[:,j,2]<10),('oov',~v),('blank',o[:,6,4]==0)]:
   if not i.any():continue
   rows.append([k+1,j,g,i.sum(),(d[i]>0).sum(),(d[i]<0).sum(),*ci(d[i],y[i]),p[i].mean(),t[i].mean(),(p[i]>0).sum(),(p[i]<0).sum()])
   if j==9 and g in ('miss','matched','lowtie','all'):print(k,g,i.sum(),np.round(rows[-1][6:9],3),np.round(p[i].mean(),3))
 for j in (1,9):
  print('interaction',k,j,np.round(ci(x[:,j,0]+x[:,j+1,0]-x[:,j+2,0]-x[:,j+3,0],y)[:3],3))
table(A/'strata.csv',rows)
