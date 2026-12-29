from pathlib import Path
import numpy as np,csv,hashlib
rows=[['split','arm','stat','n','ties','mean','lo','hi','win','winlo','winhi']]
for k in (0,1):
 z=np.load(f'p774{k}.npz');assert z['code']==hashlib.sha256(Path('p774.py').read_bytes()).hexdigest();n=len(np.unique(z['y']));assert np.array_equal(z['y'],np.arange(n).repeat(20)) and len(np.unique(z['src']))==20*n
 idx=np.random.default_rng(42).integers(n,size=(10000,n));v=z['ap'].astype('f8').reshape(-1,2,5)*100
 for j,arm in enumerate(['DD','P376','cos_DD','cos_natural','CLS']):
  for l,measure in enumerate(['mean','last'],1):
   x=z['detail'][:,:,l,j];d=np.sign(x[:,0]-x[:,1]);delta=d*(v[:,0,j]-v[:,1,j]);den=(d!=0).reshape(n,20).sum(1);row=[k+1,arm,measure,den.sum(),len(x)-den.sum()]
   for y in [delta,(.5+.5*np.sign(delta))*(d!=0)*100]:
    g=y.reshape(n,20).sum(1);b=g[idx].sum(1)/den[idx].sum(1);row.extend([g.sum()/den.sum(),*np.quantile(b,[.025,.975])])
   rows.append(row);print(row[:5],np.round(row[5:],3))
with open('results775.csv','w',newline='')as f:csv.writer(f).writerows(rows)
