import numpy as np,hashlib,csv
from pathlib import Path
R=[['split','selection','term','N','n_classes','delta','low','high','wins','losses']]
for k in range(2):
 z=np.load(f'p825{k}.npz');b=np.load(f'p824{k}.npz');assert z['code']==hashlib.sha256(Path('p825.py').read_bytes()).hexdigest() and all(np.array_equal(z[t],b[t])for t in ('y','src','ids','proof'));a=z['detail'];assert np.array_equal(a[:,:2],b['detail'][:,:2]);assert z['checks'].max()<1e-6
 y=z['y'].repeat(2);n=int(y.max())+1;idx=np.random.default_rng(42).integers(n,size=(10000,n));v,h,o,r=100*a[:,:4].T;name,add,hit,don=a[:,4:].T;assert np.array_equal(add,(1-hit)*don);assert np.array_equal(o[add==0],v[add==0]) and np.array_equal(h[add==0],r[add==0]);print('ext',k+1,'hit/entered',hit.sum(),add.sum())
 def run(tag,m):
  den=np.bincount(y,weights=m);db=den[idx].sum(1)
  for term,x in [('all',h-v),('onlyName',o-v),('noName',r-v),('interact',h-o-r+v),('shapName',(o-v+h-r)/2),('shapRest',(r-v+h-o)/2)]:
   num=np.bincount(y,weights=m*x);nb=num[idx].sum(1);ci=np.percentile(nb[db>0]/db[db>0],[2.5,97.5]);row=[k+1,tag,term,int(m.sum()),sum(den>0),num.sum()/den.sum(),*ci,sum(x[m]>0),sum(x[m]<0)];R.append(row)
   if tag=='all' or term=='noName':print(tag,term,m.sum(),np.round(row[5:8],4))
 run('all',y>=0);run('missing',(name<0));run('valid',name>=0);run('both_absent',(hit+don==0)&(name>=0));run('enters',add==1);run('already',hit==1)
with open('name825.csv','w',newline='')as f:csv.writer(f).writerows(R)
