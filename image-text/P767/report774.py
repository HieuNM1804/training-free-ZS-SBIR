from pathlib import Path
import numpy as np,hashlib,csv
out=[['split','arm','measure','mean','lo','hi']]
for k in (0,1):
 z=np.load(f'p774{k}.npz');p=np.load(f'p767{k}.npz');assert z['code']==hashlib.sha256(Path('p774.py').read_bytes()).hexdigest();assert all(np.array_equal(z[s],p[s])for s in ['y','ids','src','proof']);print('replay',k,abs(z['ap']-p['ap']).max(),abs(z['p']-p['p']).max(),max(z['checks']));assert z['checks'].max()<1e-6 and np.allclose(z['ap'],p['ap'],atol=1e-6)
 n=len(np.unique(z['y']));assert np.array_equal(z['y'],np.arange(n).repeat(20));idx=np.random.default_rng(42).integers(n,size=(10000,n));v=z['detail'].reshape(n,40,7,7).mean(1);assert np.isfinite(v).all() and np.all((v[:,1:]>=0)&(v[:,1:]<=1));s=np.concatenate([v.mean(0,keepdims=True),v[idx].mean(1)]);s[:,1:]*=100
 for j,m in enumerate(['DD','P376','cos_DD','cos_natural','CLS','NL','LN','diff_DD','diff_P376','photo_nonlinear','sketch_nonlinear']):
  a=s[:,:,j] if j<7 else s[:,:,[0,1,1,1][j-7]]-s[:,:,[2,3,5,6][j-7]]
  for name,t in zip(['wrong200','mean','last','forward','forward_last','rev','rev_last'],a.T):out.append([k+1,m,name,t[0],*np.quantile(t[1:],[.025,.975])])
  print(k+1,m,np.round(a[0],3),'CI',np.round(np.quantile(a[1:,1],[.025,.975]),3))
with open('results774.csv','w',newline='')as file:csv.writer(file).writerows(out)
