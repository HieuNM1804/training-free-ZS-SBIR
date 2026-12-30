from pathlib import Path
import numpy as np,csv,hashlib
sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
rows=[]
for k,C in enumerate([25,21]):
 b=np.load(f'p1045{k}.npz');assert str(b['code'])==sha('p1045.py') and str(b['ref'])==sha(f'p1044{k}.npz');y=b['y'];I=np.random.default_rng(42).integers(C,size=(10000,C));print(k+1,'sec',float(b['elapsed']))
 n=b['n'];X=b['out']/np.maximum(n[:,:,None,None],1);W=X[:,:,:,0]-X[:,:,:,2:].mean(-1)
 assert np.array_equal(b['out'][:,:,0,:],np.load(f'p1044{k}.npz')['out'][:,:,1:])
 for j,tag in enumerate(['all','wrong','right','right_minus_wrong']):
  m=n[:,j]>0 if j<3 else (n[:,1]>0)&(n[:,2]>0);den=np.bincount(y[m],minlength=C)[I].sum(1);ok=den>0;Q=W[m,j] if j<3 else W[m,2]-W[m,1];Y=y[m]
  for name,x in zip(['both','photo','sketch','sketch_minus_photo'],[*Q.T,Q[:,2]-Q[:,1]]):
   r=np.bincount(Y,100*x,minlength=C)[I].sum(1);loo=[100*x[Y!=c].mean()for c in range(C)];v=[100*x.mean(),*np.percentile(r[ok]/den[ok],[2.5,97.5]),min(loo),max(loo)];rows.append([k+1,tag,name,m.sum(),*v]);print(tag,name,m.sum(),np.round(v[:3],4))
with open('effects1045.csv','w',newline='')as f:
 w=csv.writer(f);w.writerow('split tag measure nq estimate lo hi loo_min loo_max'.split());w.writerows(rows)
