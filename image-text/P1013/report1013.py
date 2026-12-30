from pathlib import Path as P
import numpy as np,csv,hashlib
sha=lambda f:hashlib.sha256(P(f).read_bytes()).hexdigest()
rows=[]
for k,C in enumerate([25,21]):
 a=np.load(f'p1013{k}.npz');f=f'../P930/p931b{k}.npz';b=np.load(f);y=a['y'];n=np.bincount(y);X=a['out'];ap=X[:,0];A=X[:,1];best=X[:,1:34].max(1);tail=X[:,34];upper=np.maximum(best,tail)
 assert len(n)==C and all(n==40) and sha('p1013.py')==str(a['code']) and sha(f)==str(a['ref']) and all(np.array_equal(a[i],b[i])for i in ('y','idx')) and np.max(abs(ap-b['ap'][:,3]))<1e-5 and (tail>=A-1e-7).all()
 print(k,'time',float(a['elapsed']),int(a['peak']),'max error',max(a['err']),'n, mean AP delta',len(A),abs(A-ap).mean()*100)
 sel=np.random.default_rng(42).integers(C,size=(10000,C))
 for key,v in [('P376',ap),('double',A),('remove_first',X[:,2]),('top32',best),('tail',tail),('upper',upper),('gain',upper-A),('top32gain',best-A),('tail_gap',upper-best)]:
  z=np.bincount(y,100*v);lo,hi=np.percentile(z[sel].sum(1)/n[sel].sum(1),[2.5,97.5]);rows.append([k+1,key,v.mean()*100,lo,hi]);print(key,*np.round(rows[-1][2:],5))
with P('effects1013.csv').open('w',newline='')as f:
 w=csv.writer(f);w.writerow(['split','metric','mean','lower','upper']);w.writerows(rows)
