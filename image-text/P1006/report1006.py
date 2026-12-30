import numpy as np,hashlib,csv
from pathlib import Path as P
sha=lambda f:hashlib.sha256(P(f).read_bytes()).hexdigest()
rows=[]
for k,C in enumerate([25,21]):
 f=f'../P961/p961{k}.npz';b=np.load(f);a=np.load(f'p1006{k}.npz');y=a['y'];ap=a['ap'];words=a['words'];n=np.bincount(y)
 assert str(a['code'])==sha('p1006.py') and str(a['ref'])==sha(f)
 assert np.all(y==b['y']) and np.array_equal(a['idx'],b['idx']) and np.all(n==40) and len(n)==C
 assert ap.shape==(12,40*C) and np.max(abs(ap[-1]-b['ap'][:,0]))<1e-5 and max(a['checks'])<2e-5 and np.isfinite(ap).all()
 sel=np.random.default_rng(42).integers(C,size=(10000,C))
 for i in range(12):
  d=(ap[i]-ap[-1])*100;v=np.bincount(y,d);lo,hi=np.percentile(v[sel].sum(1)/n[sel].sum(1),[2.5,97.5])
  rows.append(dict(split=k+1,layer=i+1,mAP=100*ap[i].mean(),delta=d.mean(),lower=lo,upper=hi,classes_up=int((v>0).sum()),queries_up=int((d>0).sum()),top1_retention=(words[i]==words[-1]).mean(),spread=a['stats'][i,0],std_sketch=a['stats'][i,1],std_photo=a['stats'][i,2],elapsed=a['cost'][i]))
 print('Ext',k+1,'AP by block',np.round(ap.mean(1)*100,3),'AP err KD err elapsed peak',max(a['err']),max(a['checks']),a['elapsed'],a['peak']);print({j:round(float(x),5)for j,x in rows[-2].items()})
with P('effects1006.csv').open('w',newline='')as h:
 w=csv.DictWriter(h,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
