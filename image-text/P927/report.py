from pathlib import Path as P
import numpy as np,csv,hashlib,json
sha=lambda p:hashlib.sha256(P(p).read_bytes()).hexdigest()
rows=[['ext','cut','type','effect','mean','low','high','min_loo','max_loo']]
for i in [0,1]:
 a=np.load(f'p927{i}.npz');b=np.load(f'../P924/p924c{i}.npz');assert sha('p927.py')==str(a['code']) and str(a['cache'])==str(b['cache']) and np.array_equal(a['ap'],b['D'][0]) and np.array_equal(a['idx'],b['idx']) and np.array_equal(a['y'],b['y']);y=a['y'];C=len(set(y));assert (np.bincount(y)==40).all() and a['err'].max()<2e-5
 ix=np.random.default_rng(42).integers(C,size=(10000,C))
 for n,R in zip(a['n'],a['R']):
  for name,z in zip(['wrong','right'],R*100/40):
   u,b1,c,r=z.T;assert abs(u-b1-c).max()<1.e-6
   for what,x in [('total',u),('linear',b1),('other',c),('diff',b1-c),('null',r),('paired',u-r)]:
    j=(x.sum()-x)/(C-1);line=[i+1,n,name,what,x.mean(),*np.percentile(x[ix].mean(1),[2.5,97.5]),j.min(),j.max()];print(*line[:4],np.round(line[4:7],4));rows.append(line)
with open('effects927.csv','w',newline='')as f:csv.writer(f).writerows(rows)
