from pathlib import Path as P
import numpy as np, hashlib,csv
sha=lambda f:hashlib.sha256(P(f).read_bytes()).hexdigest()
rows=[['split','population','metric','mean','lo','hi','n','classes']];by=[['split','population','metric','class','mean','n']]
for k in [0,1]:
 a=np.load(f'p946{k}.npz');p=np.load(f'../P930/p930{k}.npz');assert sha('p946.py')==str(a['code']) and sha(f'../P930/p930{k}.npz')==str(a['ref']) and all(np.array_equal(a[z],p[z])for z in ['y','idx']);Y=a['y'];n=len(Y);C=len(set(Y));d=np.bincount(Y);assert np.all(d==40) and np.all(a['sources']>=0);sel=np.random.default_rng(42).integers(C,size=(10000,C));x=a['stats']*100;assert np.all((x>=0)&(x<=100));print(k+1,'index and ms per query and bytes',a['built'],a['elapsed']*1000/n,a['peak'],a['gpu'],a['torch'])
 for j,kind in enumerate(['source_vs_same','source_vs_other','non_source_vs_other']):
  t,r,b,c,u,h=x[:,:,j].T
  for name,v in [('target',t),('equal_gain',r),('strata_gain',b),('context',c),('identity',u),('shuffle',h),('target-identity',t-u),('target-shuffle',t-h)]:
   z=np.bincount(Y,v);row=[k+1,kind,name,v.mean(),*np.percentile(z[sel].sum(1)/d[sel].sum(1),[2.5,97.5]),n,C];rows.append(row);by.extend([[k+1,kind,name,i,z[i]/d[i],d[i]] for i in range(C)])
   if j!=1:print(kind,name,np.round(row[3:6],3))
for f,b in [('effects946.csv',rows),('classes946.csv',by)]:
 with open(f,'w',newline='')as g:csv.writer(g).writerows(b)
