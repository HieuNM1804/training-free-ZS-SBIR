from pathlib import Path
import numpy as np,csv,hashlib
sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
rows=[]
for k,C in enumerate((25,21)):
 b=np.load(f'p1036{k}.npz');assert str(b['code'])==sha('p1036.py') and str(b['ref'])==sha(f'p1034{k}.npz');y=b['y'];q=b['res'];rng=np.random.default_rng(42);I=rng.integers(C,size=(10000,C))
 def ci(tag,v,m):
  cnt=np.bincount(y[m],minlength=C);den=cnt[I].sum(1);keep=den>0;r=np.bincount(y[m],v[m],minlength=C);z=[k+1,tag,m.sum(),len(m)-m.sum(),v[m].mean(),*np.percentile(r[I].sum(1)[keep]/den[keep],[2.5,97.5])];rows.append(z);print(tag,z[2:4],np.round(z[-3:],4))
 V=q[:,:,1:]/np.maximum(q[:,:,0,None],1)
 for i,name in enumerate(['P376','cov','entry','exit']):
  for j,kind in enumerate(['hits','null','any','excess']):ci(name+'_'+kind,V[i,:,j],q[i,:,0]>0)
 ci('difference',V[2,:,3]-V[3,:,3],(q[2,:,0]>0)&(q[3,:,0]>0))
with open('effects1036.csv','w',newline='')as f:
 w=csv.writer(f);w.writerow('split tag n missing mean lo hi'.split());w.writerows(rows)
