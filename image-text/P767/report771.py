from pathlib import Path
import numpy as np,csv,hashlib
out=[['split','depth','mode','stat','mean','lo','hi']]
for k in (0,1):
 z=np.load(f'p771{k}.npz');p=np.load(f'p767{k}.npz');assert z['code']==hashlib.sha256(Path('p771.py').read_bytes()).hexdigest();assert all(np.array_equal(z[s],p[s]) for s in ['y','ids','src','ap','p','proof']);d=z['detail'];print(k,'audit',max(z['checks']),d.shape);assert z['checks'].max()<1e-8 and abs(d[...,1]-d[...,2]-d[...,3]).max()<1e-8
 n=len(np.unique(z['y']));assert np.array_equal(z['y'],np.arange(n).repeat(20));idx=np.random.default_rng(42).integers(n,size=(10000,n));v=d.reshape(n,40,4,2,4).mean(1);s=np.concatenate([v.mean(0,keepdims=True),v[idx].mean(1)])
 for j,m in enumerate(['DD','P376','cos_DD','cos_natural']):
  for l,depth in enumerate(['all','200']):
   x=s[:,j,l];print(k+1,m,depth,np.round(100*x[0],3),np.round(100*np.quantile(x[:,3],[.025,.975]),3))
   for name,a in zip(['mass','P','N','P-N'],x.T):
    lo,hi=np.quantile(a[1:],[.025,.975]);out.append([k+1,depth,m,name,100*a[0],100*lo,100*hi]);
with open('results771.csv','w',newline='')as file:csv.writer(file).writerows(out)
