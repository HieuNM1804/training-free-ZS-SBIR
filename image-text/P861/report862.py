import numpy as np,csv,hashlib
from pathlib import Path
rows=[['split','class','n','term','mean','lo','hi','base','new','replay_error']]
for k in (0,1):
 d=np.load(f'p862{k}.npz');old=np.load(f'../P857/p857{k}.npz');idx=d['idx'];y=d['y'];g=d['grp'];a=d['ap'].astype(float)*100;base=np.load(f'../P376/{k}.npz');other=100*base['scores'][idx,k,2].astype(float);assert np.array_equal(y,base['y'][idx])
 assert d['code']==hashlib.sha256(Path('p862.py').read_bytes()).hexdigest();assert np.array_equal(y,old['y'][idx]);print('safe',k,len(idx),abs(a[:,0]-other).max(),d['err'].max(),abs(a[:,4]-a[:,1]).max(),np.unique(d['b']))
 assert abs(a[:,0]-other).max()<.01 and d['err'].max()<.00001
 x,z,b,r,v=a.T;eff=.5*((b-x)+(z-r));ref=.5*((r-x)+(z-b));assert np.allclose(eff+ref,z-x)
 for c in np.unique(y):
  m=y==c;_,f=np.unique(g[m],return_inverse=True);n=np.bincount(f);bs=np.random.default_rng(42).integers(len(n),size=(10000,len(n)));name=old['classes'][c];print(name,round(x[m].mean(),4),round(z[m].mean(),4))
  for label,val in [('total',z-x),('common',eff),('individual',ref),('common_only',b-x),('individual_only',r-x)]:
   u=np.bincount(f,weights=val[m]);ci=np.percentile(u[bs].sum(1)/n[bs].sum(1),[2.5,97.5]);row=[k+1,name,m.sum(),label,val[m].mean(),*ci,x[m].mean(),z[m].mean(),abs(v[m]-z[m]).mean()];rows.append(row);print(label,np.round(row[4:7],4))
with open('results862.csv','w',newline='')as t:csv.writer(t).writerows(rows)
