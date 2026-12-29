from pathlib import Path
import numpy as np,csv,hashlib
out=[['split','group','n','stat','mean','lo','hi']]
for k in (0,1):
 z=np.load(f'p785{k}.npz');p=np.load(f'../P767/p767{k}.npz');assert z['code']==hashlib.sha256(Path('p785.py').read_bytes()).hexdigest();assert all(np.array_equal(z[s],p[s]) for s in ['ids','y','src','proof']);err=abs(z['ap']-p['ap'][:,1]);print('audit',k,err.max(),max(z['checks']));assert err.max()<2e-6 and max(z['checks'])<2e-5
 a=z['ap'];y=z['y'].repeat(2);n=len(np.unique(y));idx=np.random.default_rng(42).integers(n,size=(10000,n));d=z['detail'];print('mass check',abs(d[:,1]-(1-d[:,0])*(z['p']>0)).mean());hit=z['p']>0
 for tag,sel in [('partial',hit&(a<.5)),('good',hit&(a>=.5)),('all',hit)]:
  den=np.bincount(y,weights=sel*d[:,1]);w=den[idx].sum(1);print(k+1,tag,sel.sum(),den.sum()/len(y))
  for j,m in enumerate(['same','overlap','remove_wrong','remove_right','remove_first','wrong_out','right_out','wrong_better','different_and_fixed','order_error'],2):
   num=np.bincount(y,weights=sel*d[:,j]);v=num[idx].sum(1);row=[k+1,tag,sum(sel),m,100*num.sum()/den.sum(),*np.percentile(100*v[w>0]/w[w>0],[2.5,97.5])];out.append(row)
   if tag=='partial' or j in [2,10]:print(m,np.round(row[4:],2))
with open('results785.csv','w',newline='')as f:csv.writer(f).writerows(out)
