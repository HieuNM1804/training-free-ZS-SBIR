from pathlib import Path
import numpy as np,csv,hashlib
sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
rows=[]
for k,C in enumerate([25,21]):
 b=np.load(f'p1044{k}.npz');assert str(b['code'])==sha('p1044.py') and str(b['ref'])==sha(f'p1042{k}.npz');y=b['y'];I=np.random.default_rng(42).integers(C,size=(10000,C));print(k+1,'sec',float(b['elapsed']),'err',b['err'],b['energy_err'],'energies',b['energy'],'cos',b['align'])
 for j,tag in enumerate(['all','wrong','right']):
  a=b['out'][:,j];m=a[:,0]>0;den=np.bincount(y[m],minlength=C)[I].sum(1);ok=den>0;X=a[m,1:]/a[m,:1];W=X[:,2:].mean(1);Y=y[m]
  for name,x in [('removed',X[:,0]),('rotation',X[:,1]),('null',W),('gap',X[:,0]-W)]+[(f'gap_{i}',X[:,0]-X[:,i+2])for i in range(8)]:
   r=np.bincount(Y,100*x,minlength=C)[I].sum(1);loo=[100*x[Y!=c].mean()for c in range(C)];v=[100*x.mean(),*np.percentile(r[ok]/den[ok],[2.5,97.5]),min(loo),max(loo)];rows.append([k+1,tag,name,m.sum(),a[:,0].sum(),*v]);
   if name=='gap' or j==0 and name in ('removed','null'):print(tag,name,np.round(v,4))
with open('effects1044.csv','w',newline='')as f:
 w=csv.writer(f);w.writerow('split tag measure nq pairs estimate lo hi loo_min loo_max'.split());w.writerows(rows)
