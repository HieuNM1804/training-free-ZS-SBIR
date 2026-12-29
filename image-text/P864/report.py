from pathlib import Path
import numpy as np,csv,hashlib,json
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
rows=[['ext','name','n','ap','reference','delta','lo','hi','classes_plus','classes','gain','loss']];audit={}
for k in range(2):
 a=np.load(f'p864{k}.npz');b=np.load(f'../P630/d630{k}.npz');assert str(a['code'])==sha('p864.py');assert all(np.array_equal(a[t],b[t]) for t in ['y','idx']);y=a['y'];w=np.bincount(y);assert (w==40).all() and len(y)==[1000,840][k]
 err=np.max(abs(a['scores'][:,:,:2]-b['scores'][:,:,:2]));assert err<2e-5,err
 audit[k]=dict(baseline_max_abs=float(err),kd_diff=a['checks'].tolist());ap=a['scores'][:,0].astype(float)*100;boot=np.random.default_rng(42).integers(len(w),size=(10000,len(w)))
 names=['DD','P376','signed','positive','winner','loser','swap','equal']
 for j,name in enumerate(names):
  for ref in [0,1]+([7] if j==6 else []):
   d=ap[:,j]-ap[:,ref];z=np.bincount(y,weights=d)/w;ci=np.percentile(z[boot].mean(1),[2.5,97.5]);rows.append([k+1,name,len(y),ap[:,j].mean(),names[ref],d.mean(),*ci,(z>0).sum(),len(w),np.maximum(d,0).mean(),np.minimum(d,0).mean()]);
   if ref==1:print(k+1,name,np.round([ap[:,j].mean(),d.mean(),*ci],3))
with open('results.csv','w',newline='')as f:csv.writer(f).writerows(rows)
print(audit);Path('manifest.json').write_text(json.dumps(dict(checks=audit,sha256={f.name:sha(f)for f in sorted(Path().iterdir()) if f.suffix in {'.py','.npz','.md','.csv'}}),indent=2))
