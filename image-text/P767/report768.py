from pathlib import Path
import numpy as np,csv,hashlib
rows=[['split','condition','stat','mean','lo','hi']]
for k in range(2):
 f=np.load('p768%d.npz'%k);z=np.load('p767%d.npz'%k);assert f['code']==hashlib.sha256(Path('p768.py').read_bytes()).hexdigest();assert all(np.array_equal(f[a],z[a]) for a in ('y','ids','src','proof'));assert f['checks'].max()<1e-8
 print('replay',k,abs(f['ap']-z['ap']).max(),abs(f['p']-z['p']).max(),'enumeration',max(f['checks']));assert np.allclose(f['ap'],z['ap'],atol=1e-6)
 n=len(np.unique(f['y']));assert np.array_equal(f['y'],np.arange(n).repeat(20));x=f['detail'].reshape(n,20,5,5).mean(1);idx=np.random.default_rng(42).integers(0,n,(10000,n));r=np.concatenate([x.mean(0,keepdims=True),x[idx].mean(1)]);mu,d,g,v,t=r.transpose(2,0,1);assert (v>0).all()
 for name,y in zip(['loss','D','G','V','ties','D/V','G/V','(D-G)/V'],[mu,d,g,v,t,d/v,g/v,(d-g)/v]):
  for j,m in enumerate(['DD','P376','cos_DD','cos_natural','CLS','diff_DD','diff_P376']):
   q=100*(y[:,j] if j<5 else y[:,j-5]-y[:,j-3]);row=[k+1,m,name,q[0],*np.quantile(q[1:],[.025,.975])];rows.append(row)
   if j>4 or (j in (1,3) and name in ('D','G','V')):print(k+1,m,name,np.round(row[3:],4))
with open('results768.csv','w',newline='')as s:csv.writer(s).writerows(rows)
