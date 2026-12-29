from pathlib import Path
import numpy as np,csv,hashlib
out=[['split','pairs','n','count','stat','mean','lo','hi']]
for k in (0,1):
 z=np.load(f'p794{k}.npz');b=np.load(f'p793{k}.npz');assert str(z['code'])==hashlib.sha256(Path('p794.py').read_bytes()).hexdigest();assert all(np.array_equal(b[x],z[x])for x in ['ids','ap','p','y','src','proof']);assert z['checks'].max()<2e-5
 y=z['y'].repeat(2);n=len(np.unique(y));assert np.array_equal(y,np.arange(n).repeat(40));idx=np.random.default_rng(42).integers(n,size=(10000,n))
 for h,name in enumerate(['close','unique']):
  a=z['detail'][:,h].astype(float);p=b['detail'][:,4*h];assert np.array_equal(a[:,0],p[:,0]);print('energy replay max',np.max(abs(a[:,1]-p[:,4])));mask=a[:,0]>0;den=np.bincount(y,weights=mask);w=den[idx].sum(1);x=a[:,1:];x=np.c_[x,x[:,0]-x[:,3],x[:,0]-x[:,4],x[:,1]-x[:,2]]
  for j,what in enumerate('original sibling same_class other_class permuted orig_minus_other orig_minus_perm sibling_minus_class'.split()):
   u=x[:,j]/a[:,0].clip(1);g=np.bincount(y,weights=u*mask)[idx].sum(1);row=[k+1,name,mask.sum(),a[:,0].sum(),what,100*u[mask].mean(),*np.percentile(100*g[w>0]/w[w>0],[2.5,97.5])];out.append(row);print(k+1,name,what,np.round(row[5:],3))
with open('results794.csv','w',newline='')as f:csv.writer(f).writerows(out)
