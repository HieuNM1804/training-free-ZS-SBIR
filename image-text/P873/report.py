from pathlib import Path as P
import hashlib,csv,numpy as np,json
sha=lambda f:hashlib.sha256(P(f).read_bytes()).hexdigest()
audit={};rows=[['ext','name','base','ap','delta','lo','hi','wins','classes']]
for k in (0,1):
 a=np.load(f'p873{k}.npz');b=np.load(f'../P871/p872{k}.npz');assert all(np.array_equal(a[z],b[z])for z in ('idx','y')) and sha('p873.py')==str(a['code']);y=a['y'];w=np.bincount(y);assert (w==40).all();i=np.random.default_rng(42).integers(len(w),size=(10000,len(w)));x=a['scores'][:,0].astype(float)*100;err=x[:,:3]-b['scores'][:,11,0,:][:,[5,3,1]].astype(float)*100
 g,r,e=a['params'].transpose(1,0,2);audit[k]=[float(abs(err.mean(0)).max()),float(abs(err).max()),float(a['checks'].max()),float(a['errs'].max()),float((r==0).mean()),float((r==1).mean()),float(r.mean()),float(abs(r-e).mean())];assert audit[k][0]<.01 and audit[k][2]<2e-5 and audit[k][3]<1e-4
 names=['DD','P376','cut','P873','roll','mean','Euclid']
 for j,n in enumerate(names):
  for ref in (0,1,3):
   d=x[:,j]-x[:,ref];z=np.bincount(y,weights=d);ci=np.percentile(z[i].sum(1)/w[i].sum(1),[2.5,97.5]);rows.append([k+1,n,names[ref],x[:,j].mean(),d.mean(),*ci,(z>0).sum(),len(w)])
   if ref==1:print(k+1,n,np.round([x[:,j].mean(),d.mean(),*ci],3))
with open('effects.csv','w',newline='')as f:csv.writer(f).writerows(rows)
print(audit);P('manifest.json').write_text(json.dumps(dict(audit=audit,sha={p.name:sha(p)for p in P().iterdir()if p.suffix in {'.npz','.py','.csv','.md'}}),indent=2))
