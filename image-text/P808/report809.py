import numpy as np,csv,hashlib
from pathlib import Path
rows=[['split','group','n','term','mean','lo','hi']]
for k in (0,1):
 z=np.load(f'p809{k}.npz');base=np.load(f'../P630/d630{k}.npz');assert z['code']==hashlib.sha256(Path('p809.py').read_bytes()).hexdigest() and np.array_equal(z['idx'],base['idx']);y=z['y'];n=y.max()+1;idx=np.random.default_rng(42).integers(0,n,(10000,n));a=z['scores'][:,0].astype(float)*100;d=z['details'];print('eval,score errors, ties,baseline',z['checks'],d[:,2].max(),d[:,3:].mean(0),abs(a[:,:2]-base['scores'][:,0,:2]*100).max());dd,b,v,h,o,u,w=a.T;level=(h-b+v-o)/2;order=(o-b+v-h)/2
 for mask,group in [(y>=0,'all'),(d[:,1]>.5,'majority'),(d[:,1]<=.5,'diffuse')]:
  for name,x in dict(dd=dd,p376=b,raw=v,delta=v-b,order=order,level=level,keep_level=o-b,keep_order=h-b,onlyword=w-u,order_vs_shift=order-level).items():
   num=np.bincount(y,weights=x*mask);den=np.bincount(y,weights=mask);r=den[idx].sum(1);ci=np.percentile(num[idx].sum(1)[r>0]/r[r>0],[2.5,97.5]);rows.append([k+1,group,int(mask.sum()),name,x[mask].mean(),*ci]);
   if group=='all' or name in ('order','level'):print(group,mask.sum(),name,np.round(rows[-1][-3:],3))
with open('scale809.csv','w',newline='')as f:csv.writer(f).writerows(rows)
