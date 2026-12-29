from pathlib import Path as P
import numpy as np,hashlib,csv,json
sha=lambda f:hashlib.sha256(P(f).read_bytes()).hexdigest()
audit={};rows=[['ext','pair','effect','value','lo','hi','positive','classes']]
for k in range(2):
 a=np.load(f'p877{k}.npz');b=np.load(f'../P876/p876{k}.npz');assert all(np.array_equal(a[t],b[t]) for t in ('idx','y','cache')) and sha('p877.py')==str(a['code']);y=a['y'];w=np.bincount(y);assert (w==40).all() and len(y)==[1000,840][k];i=np.random.default_rng(42).integers(len(w),size=(10000,len(w)));x=a['scores'][:,0].astype(float).reshape(len(y),3,4)*100;gap=a['gaps'].astype(float);err=x[:,[0,2]]-b['scores'][:,3:5,0,:].astype(float)*100;mg=gap[:,[0,3]]-b['gaps'][:,3:5];audit[k]=[float(abs(err.mean(0)).max()),float(abs(err).max()),float(abs(mg).max()),float(a['checks'].max())];assert audit[k][0]<.01 and audit[k][2]<.0001 and audit[k][3]<.00002,audit
 def emit(name,d):
  z=np.bincount(y,weights=d);ci=np.percentile(z[i].sum(1)/w[i].sum(1),[2.5,97.5]);rows.append([k+1,n,name,d.mean(),*ci,(z>0).sum(),len(w)])
  if n in ['AB','BB']: print(k+1,n,name,np.round([d.mean(),*ci],5))
 for j,n in enumerate(['AA','AB','BA','BB']):
  u,v,h,b=gap[:,:,j].T;emit('S3',u);emit('numerator',(v-u+b-h)/2);emit('norm',(h-u+b-v)/2);emit('S4',b);emit('S4-S3',b-u);emit('dAP',x[:,2,j]-x[:,0,j]);emit('dAP_num',x[:,1,j]-x[:,0,j]);emit('dAP_norm',x[:,2,j]-x[:,1,j])
with open('effects.csv','w',newline='')as f:csv.writer(f).writerows(rows)
print(audit);P('manifest.json').write_text(json.dumps(dict(audit=audit,sha={p.name:sha(p)for p in P().iterdir()if p.suffix in {'.npz','.py','.csv','.md'}}),indent=2))
