from pathlib import Path
import numpy as np,csv,hashlib
out=[['split','mode','stat','mean','lo','hi']]
for k in (0,1):
 z=np.load(f'p770{k}.npz');p=np.load(f'p768{k}.npz');assert z['code']==hashlib.sha256(Path('p770.py').read_bytes()).hexdigest();assert all(np.array_equal(z[s],p[s]) for s in ['y','ids','src','ap','p','proof']);d=z['detail'];x=p['detail'];print('audit',max(z['checks']),abs(d[:,:,4]-x[:,:,3]+x[:,:,1]/2).max());assert abs(d[:,:,4]-x[:,:,3]+x[:,:,1]/2).max()<1e-8 and z['checks'].max()<1e-8
 n=len(np.unique(z['y']));assert np.array_equal(z['y'],np.arange(n).repeat(20));idx=np.random.default_rng(42).integers(n,size=(10000,n));v=d.reshape(n,20,5,8).mean(1);s=np.concatenate([v.mean(0,keepdims=True),v[idx].mean(1)])
 for j,m in enumerate(['DD','P376','cos_DD','cos_natural','CLS','diff_DD','diff_P376']):
  w=s[:,j] if j<5 else s[:,j-5]-s[:,j-3]
  for name,a in zip(['loss','Bp','Bn','Bpn','B','both','single','ties','Bp-Bn'],list(w.T)+[w[:,1]-w[:,2]]):
   lo,hi=np.quantile(a[1:],[.025,.975]);out.append([k+1,m,name,100*a[0],100*lo,100*hi]);
   if j in [1,3,6] or name=='Bp-Bn':print(k+1,m,name,np.round(out[-1][3:],3))
with open('results770.csv','w',newline='')as file:csv.writer(file).writerows(out)
