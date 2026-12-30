from pathlib import Path as P
from zipfile import ZipFile, ZIP_DEFLATED
import json,hashlib,io,numpy as np
import os
r=P(os.getenv('FP_RUN','/kaggle/working/fp_pair_30'))
with ZipFile(r/'tables.zip','w',compression=ZIP_DEFLATED,compresslevel=7) as z:
 for i in (1,2):
  w=r/f'sketchy_{i}';info=np.load(w/'eval.npz'); base=np.load(w/'scores0.npz');full=np.load(w/'scores1.npz');src=np.load(w/'loo.npy')
  def save(key,**arr):
   t=io.BytesIO();np.savez(t,**arr);z.writestr(f'{i}/{key}.npz',t.getvalue())
  save('summary',y=info['ql'],names=info['classes'],loo=src,audit=np.load(w/'audit.npy').mean(0,dtype=float),**{k:v[:,[0,1,2,8,9,11,12]] for f in [base,full] for k,v in f.items()})
  for key in ['pilot-report.npz','pilot-meta.npz','asym-meta.npz','asym.npz','base.json','gaps0.json','gaps1.json']:
   if (w/key).exists():z.write(w/key,f'{i}/{key}')
  for p in w.glob('*.log'):z.write(p,f'{i}/{p.name}')
print((r/'tables.zip').stat().st_size,ZipFile(r/'tables.zip').namelist())

