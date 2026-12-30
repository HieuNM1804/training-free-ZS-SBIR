from pathlib import Path as P
import numpy as np,csv
out=[['split','selector','difficulty','n','ss','sp','gap','lo','hi']]
for i in (1,2):
 a=np.load(f'select{i}.npz');c=len(a['y'])//40;w=np.random.default_rng(42).multinomial(c,np.ones(c)/c,10000)
 for j,label in enumerate(('P376','FP','CLIP','P376ss','FPss')):
  for title,g in [('all',a['y']>=0),('own',a['ap'][:,j]<.5),('P376',a['ap'][:,0]<.5),('FP',a['ap'][:,1]<.5)]:
   x=a['auc'][g,j,0,3];z=a['auc'][g,j,1,3];y=a['y'][g];delta=x-z;v=w@np.bincount(y,minlength=c);lo,hi=np.quantile((w@np.bincount(y,weights=delta,minlength=c))[v>0]/v[v>0],[.025,.975]);r=[i,label,title,g.sum(),*np.round([x.mean(),z.mean(),delta.mean(),lo,hi],3)];out.append(r)
   if title in ('own','all'):print(*r)
with open('selectors.csv','w',newline='')as f:csv.writer(f).writerows(out)
