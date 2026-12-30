import numpy as np,csv,hashlib,json
from pathlib import Path
sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
names=['logscore','C','max','Cphoto','R','Rswap','cos','cosSwap','logR','logSwap','dR','dCos','dLog']
out=[['fold','query','excludeSwap','metric','n','pairs','mean','lo','hi','winClass']];check={}
for k in range(2):
 a=np.load(f'p891b{k}.npz');b=np.load(f'../P887/p887{k}.npz');ids=a['ids'];assert np.array_equal(ids,b['ids']) and str(a['code'])==sha('p891b.py') and str(a['source'])==str(b['source']) and not a['checks'].any();assert np.all(ids!=a['match']) and np.all(ids//16==a['match']//16);y=ids//32;n=y.max()+1;assert n==42-k and (ids//16%2==k).all();idx=np.random.default_rng(42).integers(n,size=(10000,n));check[k]=len(ids)
 for j,read in enumerate(['N50','N49','F49']):
  for e in (0,1):
   z=a['D'][:,j,e];ok=np.isfinite(z[:,0]);assert (ok==(a['counts'][:,j,:,e].sum(1)>0)).all();w=np.bincount(y[ok],minlength=n);den=w[idx].sum(1);z=z[ok];z=np.column_stack((z,z[:,4:10:2]-z[:,5:10:2]))
   for name,v in zip(names,z.T):
    u=np.bincount(y[ok],weights=v,minlength=n);bounds=np.percentile(u[idx].sum(1)/den,[2.5,97.5]);row=[k,read,e,name,len(z),a['counts'][:,j,:,e].sum(),v.mean(),*bounds,(u>0).sum()];out.append(row)
    if read!='N50' and not e and name in ['logscore','C','Cphoto','R','dR','cos','dCos','logR','dLog']:print(k,read,len(z),name,*np.round(row[6:9],5))
with open('effects.csv','w',newline='') as f:csv.writer(f).writerows(out)
Path('manifest.json').write_text(json.dumps(dict(n=check,sha={x.name:sha(x) for x in Path().iterdir() if x.suffix in ['.py','.md','.csv','.npz']}),indent=2))
