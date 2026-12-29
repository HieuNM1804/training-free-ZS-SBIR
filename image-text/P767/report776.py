from pathlib import Path
import numpy as np,csv,hashlib
rows=[['split','arm','subset','ny','n','mean','lo','hi','median','negclass','looMin','looMax','one_zero','two_zero']]
for k in (0,1):
 z=np.load(f'p774{k}.npz');assert z['code']==hashlib.sha256(Path('p774.py').read_bytes()).hexdigest();n=len(np.unique(z['y']));assert np.array_equal(z['y'],np.arange(n).repeat(20));idx=np.random.default_rng(42).integers(0,n,(10000,n));a=z['ap'].astype('f8').reshape(-1,2,5)*100
 for j,m in enumerate(['DD','P376','cos_DD','cos_natural','CLS']):
  x=z['detail'][:,:,1,j];sign=np.sign(x[:,0]-x[:,1]);d=sign*(a[:,0,j]-a[:,1,j]);zeros=(a[:,:,j]==0).sum(1)
  for name,q in [('all',sign!=0),('bothpositive',(sign!=0)&(zeros==0))]:
   counts=np.bincount(z['y'],weights=q);g=np.bincount(z['y'],weights=q*d);b=g[idx].sum(1)/counts[idx].sum(1);r=(g.sum()-g)/(counts.sum()-counts);row=[k+1,m,name,(counts>0).sum(),q.sum(),d[q].mean(),*np.quantile(b,[.025,.975]),np.median(d[q]),sum(g<0),r.min(),r.max(),sum(q&(zeros==1)),sum(q&(zeros==2))];rows.append(row)
   if j<2:print(row[0:3],np.round(row[3:],3))
with open('results776.csv','w',newline='')as f:csv.writer(f).writerows(rows)
