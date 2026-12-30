from pathlib import Path
import numpy as np,csv,hashlib
sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
rows=[['Ext','anchor','signal','sketch','pairs','mean','lo','hi','positive_classes']]
for k in (0,1):
 a=np.load(f'p901b{k}.npz');r=np.load(f'../P896/p897{k}.npz');assert str(a['code'])==sha('p901b.py') and str(a['src'])==sha(f'../P896/p897{k}.npz') and np.array_equal(a['y'],r['y']) and max(a['checks'])<2e-5
 y=a['y'];n=len(np.unique(y));idx=np.random.default_rng(42).integers(n,size=(10000,n));print('AP err',a['checks'].max())
 for j,label in enumerate(('P376','DD')):
  ok=a['n'][:,j]>0;w=np.bincount(y[ok],minlength=n);den=w[idx].sum(1);assert min(den)>0
  for h,name in enumerate(('J','sketch','photo','P376','DD')):
   v=a['D'][ok,j,h];assert np.isfinite(v).all();u=np.bincount(y[ok],weights=v,minlength=n);row=[k+1,label,name,len(v),a['n'][:,j].sum(),v.mean(),*np.percentile(u[idx].sum(1)/den,[2.5,97.5]),(u>0).sum()];rows.append(row);print(*row[:5],*np.round(row[5:8],5),row[-1])
with open('effects.csv','w',newline='')as f:csv.writer(f).writerows(rows)
