import numpy as np,csv,hashlib
from pathlib import Path
R=[['split','group','n','mean','contrib','lo','hi','gain','loss']]
for k in range(2):
 z=np.load(f'p825{k}.npz');a=z['detail'];assert z['code']==hashlib.sha256(Path('p825.py').read_bytes()).hexdigest();y=z['y'].repeat(2);n=int(y.max()+1);idx=np.random.default_rng(42).integers(n,size=(10000,n));v,h,o,r=100*a[:,:4].T;name,add,x,q=a[:,4:].T;d=r-v;ent=add==1;missing=name<0;own=x==1;none=(q+x==0)&~missing
 assert np.all(ent+0+missing+own+none==1);assert np.allclose(d,np.load(f'p824{k}.npz')['detail'][:,1]*100-v-(h-r))
 for lab,m in [('all',y>=0),('donor_only',ent),('neither',none),('already',own),('missing',missing),('except_donor_only',~ent),('valid_except',~(ent|missing))]:
  num=np.bincount(y,weights=d*m);den=np.bincount(y);ci=np.percentile(num[idx].sum(1)/den[idx].sum(1),[2.5,97.5]);row=[k+1,lab,m.sum(),d[m].mean(),num.sum()/len(y),*ci,(d[m]>0).sum(),(d[m]<0).sum()];R.append(row);print(k+1,lab,np.round(row[2:],3))
with open('contrib826.csv','w',newline='')as f:csv.writer(f).writerows(R)
