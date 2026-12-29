import numpy as np,hashlib,csv
from pathlib import Path
rows=[['ext','group','term','n','conditional','contrib','low','high']]
for k in range(2):
 z=np.load(f'p834{k}.npz');b=np.load(f'../P808/p825{k}.npz');assert all(np.array_equal(z[f],b[f]) for f in ('src','ids','y','proof'));assert all(x['code']==hashlib.sha256(Path(p).read_bytes()).hexdigest()for x,p in [(z,'p834.py'),(b,'../P808/p825.py')]);x=z['detail'];a=b['detail'];assert np.array_equal(a[:,:2],x[:,:2]);y=z['y'].repeat(2);n=y.max()+1;assert np.array_equal(y,np.arange(n).repeat(40));ix=np.random.default_rng(42).integers(n,size=(10000,n));m=a[:,5]==1;assert np.array_equal(m,(a[:,6]==0)&(a[:,7]==1));v,h,c,r,no,_,rank,_=x[:,:8].T*100
 for tag,g in [('donor',m),('rest',~m),('all',y>=0)]:
  for key,d in dict(full=h-v,C=c-v,missed=h-c,context_gap=c-no,rank_gap=c-rank,more_hits=x[:,9]-x[:,10],rank_hits=x[:,9]-x[:,11],shareC=.5*(c-v+h-r)).items():
   p=(g*d).reshape(n,40).mean(1);row=[k+1,tag,key,g.sum(),d[g].mean(),p.mean(),*np.percentile(p[ix].mean(1),[2.5,97.5])];rows.append(row)
   if key in ('full','C','missed','more_hits','shareC'):print(k+1,tag,key,g.sum(),np.round(row[4:],4))
with open('groups837.csv','w',newline='')as f:csv.writer(f).writerows(rows)
