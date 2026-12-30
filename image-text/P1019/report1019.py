import csv,hashlib,json,numpy as np
from pathlib import Path as P
sha=lambda f:hashlib.sha256(P(f).read_bytes()).hexdigest()
rows=[];lines=[]
for k,C in enumerate([25,21]):
 a=np.load(f'p1019{k}.npz');b=np.load(f'../P1018/p1018b{k}.npz');y=a['y'];n=np.bincount(y);R=a['records'];ap=a['out'][:,k,0,0].astype(float)
 assert len(n)==C and (n==40).all() and str(a['code'])==sha('p1019.py') and str(a['ref'])==sha(f'../P930/p931b{k}.npz') and all(np.array_equal(a[t],b[t]) for t in ('idx','y'))
 print(k+1,'time',float(a['elapsed']),'max replay',np.max(abs(a['out']-b['out'])),max(a['err']))
 assert np.max(abs(a['out']-b['out']))<1e-5 and np.isfinite(R).all() and R.shape==(C*40,5,6)
 sel=np.random.default_rng(42).integers(C,size=(10000,C))
 for j,key in enumerate(['both','both_random','either','either_random','DD']):
  U,lo,hi,opt,M,h=R[:,j].T
  assert (U>=M-1e-9).all() and (M>=ap-1e-5).all() and (lo<=h).all() and (hi>=h).all()
  for name,v in [('P376',ap),('bound',U),('gain',U-ap),('preserve',M),('nohit_to_hit',(h==0)&(hi>0))]:
   z=np.bincount(y,100*v);l,r=np.percentile(z[sel].sum(1)/n[sel].sum(1),[2.5,97.5]);rows.append([k+1,key,name,100*v.mean(),l,r])
  print(key,np.round([100*ap.mean(),100*U.mean(),*rows[-3][3:],100*M.mean()],5))
  lines.append(f'| Ext-{k+1} | {key} | {100*U.mean():.3f} | {100*M.mean():.3f} | {100*(U-ap).mean():.3f} [{rows[-3][4]:.3f}, {rows[-3][5]:.3f}] |')
with P('effects1019.csv').open('w',newline='')as f:
 w=csv.writer(f);w.writerow(['split','condition','metric','mean','lower','upper']);w.writerows(rows)
P('table.md').write_text('\n'.join(lines)+'\n')
