from pathlib import Path as P
import hashlib,csv,json,numpy as np
sha=lambda p:hashlib.sha256(P(p).read_bytes()).hexdigest()
rows=[['ext','route','measure','avg','lo','hi']]
for k in range(2):
 a=np.load(f'p957{k}.npz');b=np.load(f'p956b{k}.npz');assert a['code']==sha('p957.py') and a['ref']==sha(f'p956b{k}.npz') and a['digest']==b['digest'] and np.array_equal(a['out'][:,k,:,:2],b['out'][:,:,:2]) and max(a['err'])<2e-5
 y=a['y'];C=len(set(y));sel=np.random.default_rng(42).integers(C,size=(10000,C));print('KD',max(a['err']),'cost',a['elapsed'])
 for j,name in enumerate(['P376','DD']):
  orig,best,num,after=a['out'][:,:,j].astype(float).transpose(2,1,0);allgain,topgain=best-orig;const=(best[1]*after[1]-orig[1]*num[1])/200
  def row(metric,x,d=np.ones(len(y))):
   f=lambda u:np.bincount(y,weights=u,minlength=C);h=100*f(x);v=f(d);r=[k+1,name,metric,h.sum()/v.sum(),*np.percentile(h[sel].sum(1)/v[sel].sum(1),[2.5,97.5])];rows.append(r);print(*r[:3],np.round(r[3:],5))
  row('all',allgain);row('kd200',topgain);row('fixed',const);row('difference',topgain-allgain);row('attenuation_pct',topgain-const,topgain);row('empty_pct',num[1]==0)
with open('effects957.csv','w',newline='')as f:csv.writer(f).writerows(rows)
