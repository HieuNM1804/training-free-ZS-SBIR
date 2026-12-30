"""Paired AP analysis only. No prediction, model selection, or score fusion."""
import csv,hashlib,io,json,zipfile
from pathlib import Path as P
import numpy as np
root=P(__file__).resolve().parent
sha=lambda b:hashlib.sha256(b).hexdigest()
rows=[]
for i,n,k in [(1,14179,0),(2,12694,2)]:
 sig=[];models={}
 for label,pid,name in [('DINO',1057,'fp1057a'),('B32',1060,'tu1060a-b32'),('B16',1058,'fp1058a'),('L14',1059,'fp1059a')]:
  d=root.parent/f'P{pid}';p=d/f'{name}-{i}.zip'
  assert sha(p.read_bytes())==next(r['sha'] for r in csv.DictReader((d/'checks.csv').open()) if r['split']==str(i) and r.get('backbone','b32')=='b32')
  with zipfile.ZipFile(p) as z:
   read=lambda f:z.read(f'split{i}/'+f);q=json.loads(read('check.json'));b=read(f'{n}.npz');assert sha(b)==json.loads(read(f'{n}.json'))['sha']
   a=dict(np.load(io.BytesIO(b),allow_pickle=False));y=a['label'];assert np.array_equal(a['index'],np.arange(n))
   sig.append((q['ids_sha'],q['names'],json.loads(read('index.json'))['rgb'],y.tolist()));assert sig[-1]==sig[0]
   models[label]={m:u[:,k].astype(float)*100 for m,u in zip(a['modes'],a['metrics'].transpose(1,0,2))}
 count=np.bincount(y);c=len(count);W=np.random.default_rng(42).multinomial(c,[1/c]*c,10000)
 def ci(x):return np.quantile(W@np.bincount(y,weights=x)/(W@count),[.025,.975])
 d=models['DINO']['NP-LS']; f=models['B32']['FP']
 for base,ref in [('B32',f),('B16',models['B16']['FP']),('L14',models['L14']['FP']),('best_5_B32',np.maximum.reduce(list(models['B32'].values())))]:
  for m,t in [('DINOv2_NP_LS',d),('DINOv2_CLS',models['DINO']['DINOv2-B14']),('B32_NP',models['B32']['NP'])]:
   x=t-ref;gain=x.clip(min=0);win=x>0;cl=np.bincount(y,weights=x)/count
   rows.append([i,base,m,n,ref.mean(),t.mean(),win.sum(),100*win.mean(),(x>10).sum(),(cl>0).sum(),gain.mean(),*ci(gain),np.maximum(t,ref).mean(),np.average(cl.clip(min=0),weights=count)])
   if m=='DINOv2_NP_LS': print(base,np.round(rows[-1][3:],3))
with (root/'paired.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow('split reference alternative n reference_AP alternative_AP wins wins_pct wins_gt10 class_wins oracle_gain lo95 hi95 oracle_AP class_oracle_gain'.split());w.writerows(rows)
