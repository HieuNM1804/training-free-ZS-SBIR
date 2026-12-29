from pathlib import Path
import numpy as np,csv,hashlib
idx=np.random.default_rng(42).integers(0,83,(10000,83));rows=[['sketch','component','quantity','mean','lo','hi']]
def load(n):
 files=[np.load(f'p{n}{j}.npz')for j in range(2)];assert all(f['code']==hashlib.sha256(Path(f'p{n}.py').read_bytes()).hexdigest() for f in files);print(n,[f['checks'].max()for f in files],sum(f['counts'].sum()for f in files));return np.vstack([f['v']for f in files])[np.hstack([f['ids']for f in files]).argsort()]*100
v=load(763);old=load(762);print('replay',abs(v[:,8:]-old).max());assert abs(v[:,8:]-old).max()<1e-5
for a,m in enumerate(['DD','P376']):
 ll,nl,ln,nn=v[:,4*a:4*a+4,1].transpose(1,0,2);cos=v[:,10+a,1].copy();dot=v[:,8+a,1].copy()
 for x in [cos,dot]:x[:,0]=x[:,3]
 q=((nl-ll)+(nn-ln))/2;p=((ln-ll)+(nn-nl))/2;assert abs(q+p+ll-nn).max()<1e-9
 for part,y in zip(['cos','LL','NL','LN','NN','dot','projection','sketch','photo','rounding','sketch-photo'],[cos,ll,nl,ln,nn,dot,ll-cos,q,p,dot-nn,q-p]):
  assert abs(y[:,4:9].sum(1)-y[:,0]).max()<1e-7
  for i,j in [(0,'stillwrong'),(4,'drawing'),(6,'positive'),(7,'negative'),(8,'remaining'),(9,'D-P-N'),(16,'D-alone_vs_PN')]:
   d=y[:,i];row=[m,part,j,d.mean(),*np.quantile(d[idx].mean(1),[.025,.975])];rows.append(row)
   if i==9: print(m,part,'D-P-N',np.round(row[3:],4),'alive',round(y[:,0].mean(),3),'D',round(y[:,4].mean(),3))
with open('results763.csv','w',newline='')as f:csv.writer(f).writerows(rows)
