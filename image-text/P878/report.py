from pathlib import Path as P
import numpy as np,hashlib,csv,json
sha=lambda f:hashlib.sha256(P(f).read_bytes()).hexdigest()
audit={};rows=[['ext','method','mAP','P200','first','margin','vs','delta','lo','hi','positive','classes']]
for k in range(2):
 a=np.load(f'p878{k}.npz');b=np.load(f'../P871/p872{k}.npz');assert all(np.array_equal(a[t],b[t]) for t in ('idx','y','cache')) and sha('p878.py')==str(a['code']);y=a['y'];w=np.bincount(y);assert (w==40).all() and len(y)==[1000,840][k];i=np.random.default_rng(42).integers(len(w),size=(10000,len(w)));x=a['scores'].astype(float)*100;gap=a['margins'].astype(float);ref=b['scores'][:,[11,11,9],0,[5,3,3]].astype(float)*100;err=x[:,0,:3]-ref;audit[k]=[float(abs(err.mean(0)).max()),float(abs(err).max()),float(a['checks'].max()),float(a['normerr'])];assert audit[k][0]<.01 and audit[k][2]<.00002 and audit[k][3]<1e-5,audit
 names=['DD','P376','N49','P878','roll']
 for j,n in enumerate(names):
  for c in [0,1,2,4]:
   d=x[:,0,j]-x[:,0,c];z=np.bincount(y,weights=d);ci=np.percentile(z[i].sum(1)/w[i].sum(1),[2.5,97.5]);r=[k+1,n,*x[:,:,j].mean(0),gap[:,j].mean(),names[c],d.mean(),*ci,(z>0).sum(),len(w)];rows.append(r)
   if j==3 or c==2:print(k+1,n,np.round(r[2:6],4),names[c],np.round(r[7:10],3))
with open('effects.csv','w',newline='')as f:csv.writer(f).writerows(rows)
print(audit);P('manifest.json').write_text(json.dumps(dict(audit=audit,sha={p.name:sha(p)for p in P().iterdir()if p.suffix in {'.npz','.py','.csv','.md'}}),indent=2))
