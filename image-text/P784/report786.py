from pathlib import Path
import numpy as np,csv,hashlib
rows=[['split','group','n','stat','mean','lo','hi']]
for k in (0,1):
 z=np.load(f'p786{k}.npz');p=np.load(f'p785{k}.npz');assert str(z['code'])==hashlib.sha256(Path('p786.py').read_bytes()).hexdigest();assert all(np.array_equal(z[s],p[s])for s in ['ids','y','ap','p','src','proof']);assert z['checks'].max()<2e-5
 a=z['ap'];y=z['y'].repeat(2);n=len(np.unique(y));idx=np.random.default_rng(42).integers(n,size=(10000,n));d=z['detail'];hit=z['p']>0;print('audit',np.max(abs(d[:,0]-p['detail'][:,1])),max(z['checks']));assert np.allclose(d[:,0],p['detail'][:,1],atol=1e-6)
 for tag,sel in [('partial',hit&(a<.5)),('good',hit&(a>=.5)),('all',hit)]:
  print(k+1,tag,sel.sum());
  for i,j,name in [(1,0,'fix'),(3,2,'break'),(4,0,'match_ratio'),(5,4,'fix_matched'),(6,4,'break_matched'),(7,4,'diff')]:
   den=np.bincount(y,weights=sel*d[:,j]);num=np.bincount(y,weights=sel*d[:,i]);w=den[idx].sum(1);v=num[idx].sum(1);row=[k+1,tag,sum(sel),name,100*num.sum()/den.sum(),*np.percentile(100*v[w>0]/w[w>0],[2.5,97.5])];rows.append(row);print(name,np.round(row[4:],4))
with open('results786.csv','w',newline='')as f:csv.writer(f).writerows(rows)
