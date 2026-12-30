import numpy as np,hashlib,csv
from pathlib import Path as P
sha=lambda f:hashlib.sha256(P(f).read_bytes()).hexdigest()
rows=[]
for k,C in enumerate([25,21]):
 f=f'../P1006/p1006{k}.npz';b=np.load(f);a=np.load(f'p1007{k}.npz');y=a['y'];ap=a['ap'];n=np.bincount(y)
 assert str(a['code'])==sha('p1007.py') and str(a['ref'])==sha(f)
 assert np.all(y==b['y']) and np.array_equal(a['idx'],b['idx']) and np.all(n==40) and len(n)==C
 assert ap.shape==(4,40*C) and np.max(abs(ap[[0,3]]-b['ap'][-2:]))<1e-5 and max(a['checks'])<2e-5 and np.isfinite(ap).all()
 sel=np.random.default_rng(42).integers(C,size=(10000,C))
 z,t,u,v=ap*100;order=(u-z+v-t)/2;mass=(t-z+v-u)/2
 assert abs(order+mass-(v-z)).max()<1e-10
 for name,d in zip(['11-11','11-12','12-11','12-12','order','mass','diff','interaction','12-11_vs12'],[z,t,u,v,order,mass,order-mass,v-u-t+z,u-v]):
  w=np.bincount(y,d);lo,hi=np.percentile(w[sel].sum(1)/n[sel].sum(1),[2.5,97.5]);loo=(d.sum()-w)/(len(d)-n)
  rows.append(dict(split=k+1,metric=name,value=d.mean(),lower=lo,upper=hi,classes_up=int((w>0).sum()),queries_up=int((d>0).sum()),min_loo=loo.min(),max_loo=loo.max()))
  print(k+1,name,*np.round([d.mean(),lo,hi,loo.min(),loo.max()],4))
 print('max error/kd time peak',np.max(abs(ap[[0,3]]-b['ap'][-2:])),max(a['checks']),a['elapsed'],a['peak'])
with P('effects1007.csv').open('w',newline='')as h:
 w=csv.DictWriter(h,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
