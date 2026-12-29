from pathlib import Path
import numpy as np,csv,hashlib
out=[['split','mode','depth','stat','mean','lo','hi']]
for k in (0,1):
 z=np.load(f'p773{k}.npz');p=np.load(f'p772{k}.npz');assert z['code']==hashlib.sha256(Path('p773.py').read_bytes()).hexdigest();assert all(np.array_equal(z[s],p[s])for s in ['y','ids','src','ap','p','proof']);d=z['detail'];assert z['checks'].max()<1e-8 and np.allclose(d[...,:6],p['detail'],atol=1e-10)
 n=len(np.unique(z['y']));assert np.array_equal(z['y'],np.arange(n).repeat(20));idx=np.random.default_rng(42).integers(n,size=(10000,n));v=d.reshape(n,40,4,2,11).mean(1);s=np.concatenate([v.mean(0,keepdims=True),v[idx].mean(1)])
 for j,m in enumerate(['DD','P376','cos_DD','cos_natural']):
  x=s[:,j];r=np.concatenate([x[:,:,6:7]/x[:,:,0:1],x[:,:,7:]/x[:,:,6:7]],2);assert np.isfinite(r).all();assert (r[:,:,1]<=r[:,:,2]+1e-8).all()
  for l,depth in enumerate(['all','200','200-all']):
   a=r[:,l] if l<2 else r[:,1]-r[:,0];print(k+1,m,depth,np.round(100*a[0],2),np.round(100*np.quantile(a[1:,-1],[.025,.975]),2))
   for name,t in zip(['coverage','same','max','chance','normalized'],a.T):out.append([k+1,m,depth,name,100*t[0],*np.quantile(100*t[1:],[.025,.975])])
with open('results773.csv','w',newline='')as file:csv.writer(file).writerows(out)
