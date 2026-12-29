from pathlib import Path
import numpy as np,csv,hashlib
out=[['split','depth','mode','stat','mean','lo','hi']]
for k in (0,1):
 z=np.load(f'p772{k}.npz');p=np.load(f'p771{k}.npz');assert z['code']==hashlib.sha256(Path('p772.py').read_bytes()).hexdigest();assert all(np.array_equal(z[s],p[s])for s in ['y','ids','src','ap','p','proof']);d=z['detail'];assert z['checks'].max()<1e-8 and np.allclose(d[...,:4],p['detail'],atol=1e-10);assert abs(d[...,4]-d[...,2]-d[...,5]).max()<1e-8
 n=len(np.unique(z['y']));assert np.array_equal(z['y'],np.arange(n).repeat(20));idx=np.random.default_rng(42).integers(n,size=(10000,n));v=d.reshape(n,40,4,2,6).mean(1);s=np.concatenate([v.mean(0,keepdims=True),v[idx].mean(1)])
 for j,m in enumerate(['DD','P376','cos_DD','cos_natural']):
  for l,depth in enumerate(['all','200']):
   x=s[:,j,l];print(k+1,m,depth,np.round(100*x[0,[0,2,4,5]],3),np.round(100*np.quantile(x[1:,5],[.025,.975]),3),'share',round(100*x[0,5]/x[0,0],1))
   for name,a in zip(['mass','P','N','P-N','null','gap','share'],[*x.T,x[:,5]/x[:,0]]):
    lo,hi=np.quantile(a[1:],[.025,.975]);out.append([k+1,depth,m,name,100*a[0],100*lo,100*hi]);
with open('results772.csv','w',newline='')as file:csv.writer(file).writerows(out)
