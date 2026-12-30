"""Post-hoc, matched endpoints on the already sealed P1058 AP tables."""
from pathlib import Path
import numpy as np, csv, io, zipfile, hashlib, tarfile
rows=[]
for c in csv.DictReader(open('checks.csv')):
 i=c['split'];p=Path(f'fp1058a-{i}.zip');assert hashlib.sha256(p.read_bytes()).hexdigest()==c['sha']
 with zipfile.ZipFile(p) as z:
  assert z.testzip() is None and all(Path(k).suffix in ('','.json','.npz','.npy','.stderr') for k in z.namelist())
  a=np.load(io.BytesIO(z.read('split'+i+'/'+c['queries']+'.npz')))
 y=a['label'];n=np.bincount(y);C=len(n);W=np.random.default_rng(42).multinomial(C,[1/C]*C,10000)
 M=a['metrics'].astype(float)*100;assert list(a['modes'])==['CLIP','FP','NP','FAR','AR']
 assert len(y)==int(c['queries'])
 for tag,u,v in [('FP-NP',1,2),('FP-CLIP',1,0),('NP-CLIP',2,0),('FAR-AR',3,4)]:
  for k,metric in enumerate(['APall','P100','AP200','P200']):
   x=M[:,u,k]-M[:,v,k];g=np.bincount(y,weights=x);lo,hi=np.quantile((W@g)/(W@n),[.025,.975]);row=[i,tag,metric,x.mean(),lo,hi,int((g>0).sum()),C];rows.append(row)
   if tag=='FP-NP' and metric.startswith('AP'):print(row)
with open('cutoff.csv','w',newline='') as o:
 w=csv.writer(o);w.writerow('split contrast metric delta lo hi positive_classes classes'.split());w.writerows(rows)
