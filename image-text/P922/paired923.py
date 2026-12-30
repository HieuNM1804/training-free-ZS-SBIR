from pathlib import Path as P
import hashlib,numpy as np,csv,json
for name,value in json.loads(P('sha256.json').read_text()).items():
 if name!='paired923.csv':assert hashlib.sha256(P(name).read_bytes()).hexdigest()==value
out=[['split','cutoff','difference','mean','l95','h95','l_loo','h_loo']]
for i in (0,1):
 a=np.load(f'p923{i}.npz');y=a['y'];C=len(set(y));assert (np.bincount(y)==40).all();sel=np.random.default_rng(42).integers(C,size=(10000,C));G=a['R'].reshape(-1,3,2,C,5)*100/40;z=G[:,:,0]-G[:,:,1];v=z[:,:,:,0]-z[:,:,:,3]
 for n,m in zip(a['n'],v):
  for u,h,name in [(1,0,'N50-DD'),(1,2,'N50-visual'),(2,0,'visual-DD')]:
   x=m[u]-m[h];lo,hi=np.percentile(x[sel].mean(1),[2.5,97.5]);j=(x.sum()-x)/(C-1);out.append([i+1,n,name,x.mean(),lo,hi,j.min(),j.max()]);print(i+1,n,name,np.round(out[-1][3:],3))
with open('paired923.csv','w',newline='')as f:csv.writer(f).writerows(out)
