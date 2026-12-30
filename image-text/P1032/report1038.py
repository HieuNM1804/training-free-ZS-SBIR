from pathlib import Path
import numpy as np,csv,hashlib
sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
rows=[]
for k,C in enumerate([25,21]):
 b=np.load(f'p1038{k}.npz');assert str(b['code'])==sha('p1038.py') and str(b['ref'])==sha(f'p1034{k}.npz');y=b['y'];I=np.random.default_rng(42).integers(C,size=(10000,C));print('Ext',k+1,'sec',float(b['elapsed']),'err',b['err'].max())
 for i,tag in enumerate(['top200','wrong','right','new','new_wrong','new_right']):
  n,w,l,u=b['out'][:,i].T;m=n>0;den=np.bincount(y[m],minlength=C)[I].sum(1);ok=den>0
  def ci(x):
   a=x[m]/n[m];z=np.bincount(y[m],a,minlength=C)[I].sum(1);return [a.mean(),*np.percentile(z[ok]/den[ok],[2.5,97.5])]
  vals=[k+1,tag,m.sum(),n.sum(),*ci(100*w),*ci(l),*ci(u)];print(tag,m.sum(),int(n.sum()),np.round(vals[4:7],3),'gap',np.round(vals[7::3],6));rows.append(vals)
with open('effects1038.csv','w',newline='')as f:
 w=csv.writer(f);w.writerow('split tag nq pairs win lo hi dlog loS hiS dK loK hiK'.split());w.writerows(rows)
