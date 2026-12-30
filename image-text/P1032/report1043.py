from pathlib import Path
import numpy as np,csv,hashlib
sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
rows=[]
for k,C in enumerate([25,21]):
 b=np.load(f'p1043{k}.npz');assert str(b['code'])==sha('p1043.py') and str(b['ref'])==sha(f'p1042{k}.npz');y=b['y'];I=np.random.default_rng(42).integers(C,size=(10000,C));print('Ext',k+1,'sec',float(b['elapsed']),'err',float(b['err']))
 for j,tag in enumerate(['all','wrong','right']):
  a=b['out'][:,j];m=a[:,0]>0;den=np.bincount(y[m],minlength=C)[I].sum(1);ok=den>0;X=(a[m,1:]/a[m,:1]).reshape(-1,3,3);print(tag,m.sum(),int(a[:,0].sum()))
  W=X[:,:,1]-X[:,:,2];items=[('total',X[:,0,0]),('diag',X[:,1,0]),('off',X[:,2,0]),('remove_full',W[:,0]),('remove_diag',W[:,1]),('remove_off',W[:,2]),('diff',W[:,1]-W[:,2])]
  for name,x in items:
   r=np.bincount(y[m],100*x,minlength=C)[I].sum(1);v=[100*x.mean(),*np.percentile(r[ok]/den[ok],[2.5,97.5])];rows.append([k+1,tag,name,m.sum(),a[:,0].sum(),*v])
   if j==0 or name=='diff':print(name,np.round(v,4))
with open('effects1043.csv','w',newline='')as f:
 w=csv.writer(f);w.writerow('split tag measure nq pairs estimate lo hi'.split());w.writerows(rows)
