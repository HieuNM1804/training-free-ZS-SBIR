import csv,numpy as np,json,hashlib
from pathlib import Path as P
sha=lambda f:hashlib.sha256(P(f).read_bytes()).hexdigest()
rows=[['ext','condition','mAP','d_soft','lo','hi','wins']];aud=[['ext','tag','cov_rel','mean_L2','norm_min','norm_max']];san={}
for k in range(2):
 z=np.load(f'p868{k}.npz');r=np.load(f'../P867/p867{k}.npz');assert all(np.array_equal(z[t],r[t])for t in ('y','idx'));assert sha('p868.py')==str(z['code']);aud.extend([[k+1,*v]for v in z['audit']]);y=z['y'];w=np.bincount(y);assert (w==40).all();i=np.random.default_rng(42).integers(len(w),size=(10000,len(w)))
 a=dict(zip(z['labels'],z['v'][:,0].T.astype(float)*100));m={}
 for j,n in enumerate(['601','32875']):
  soft=a[n+'_soft'];ref=r['scores'][:,j*3+2,0,1].astype(float)*100;m[n]=[float(abs((ref-soft).mean())),float(abs(ref-soft).max())];assert m[n][0]<.01,m
  b={u:v for u,v in a.items() if u.startswith(n+'_')or u=='image'}
  for op in ('rotate','cov','unit'):b[n+'_'+op+'_avg']=np.mean([a[f'{n}_{op}_{t}']for t in [42,43,44]],0)
  for u,v in b.items():
   d=v-soft;q=np.bincount(y,weights=d)/w;ci=np.percentile(q[i].mean(1),[2.5,97.5]);rows.append([k+1,n+'_image' if u=='image'else u,v.mean(),d.mean(),*ci,int((q>0).sum())]);
   if u.split('_')[-1] in {'avg','soft','ctr','raw','image'}:print(k+1,u,round(v.mean(),3),np.round(ci,2))
 san[k]=dict(dd=m,kd=float(max(z['checks'])));assert san[k]['kd']<.00002
for name,data in [('scores',rows),('geometry',aud)]:
 with open(name+'.csv','w',newline='')as f:csv.writer(f).writerows(data)
print(san);P('manifest.json').write_text(json.dumps(dict(check=san,sha={f.name:sha(f)for f in P().iterdir()if f.suffix in {'.csv','.npz','.md','.py'}}),indent=2))
