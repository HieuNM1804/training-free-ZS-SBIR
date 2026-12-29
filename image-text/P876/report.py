from pathlib import Path as P
import numpy as np,hashlib,csv,json
sha=lambda f:hashlib.sha256(P(f).read_bytes()).hexdigest()
audit={};rows=[['ext','stage','AA','AB','BA','BB','marginAB','marginBA','gap','lo','hi','dAP','loAP','hiAP']];dif=[['ext','pair','change','lo','hi']]
for k in range(2):
 a=np.load(f'p876{k}.npz');b=np.load(f'../P875/p875{k}.npz');assert all(np.array_equal(a[t],b[t]) for t in ('idx','y','cache')) and sha('p876.py')==str(a['code']);y=a['y'];w=np.bincount(y);assert (w==40).all() and len(y)==[1000,840][k];i=np.random.default_rng(42).integers(len(w),size=(10000,len(w)));x=a['scores'][:,:,0].astype(float)*100;gap=a['gaps'].astype(float);err=x[:,5]-b['scores'][:,0,2:6].astype(float)*100;mg=gap[:,5]-b['margins'][:,2:6];audit[k]=[float(abs(err.mean(0)).max()),float(abs(err).max()),float(abs(mg).max()),float(a['checks'].max())];assert audit[k][0]<.01 and audit[k][2]<.0001 and audit[k][3]<.00002,audit
 def ci(d):
  z=np.bincount(y,weights=d);return [d.mean(),*np.percentile(z[i].sum(1)/w[i].sum(1),[2.5,97.5])]
 d=gap[:,:,1]-gap[:,:,2];ap=x[:,:,1]-x[:,:,2]
 for j in range(6):
  r=[k+1,j,*x[:,j].mean(0),*gap[:,j,1:3].mean(0),*ci(d[:,j]),*ci(ap[:,j])];rows.append(r);print(k+1,j,np.round(r[2:6],2),np.round(r[6:11],5),np.round(r[11:],2))
 for t,u in [(1,0),(2,1),(3,1),(4,3),(5,4)]:
  v=[k+1,f'S{t}-S{u}',*ci(d[:,t]-d[:,u])];dif.append(v);print(v[:2],np.round(v[2:],5))
for name,r in [('effects',rows),('contrast',dif)]:
 with open(name+'.csv','w',newline='')as f:csv.writer(f).writerows(r)
print(audit);P('manifest.json').write_text(json.dumps(dict(audit=audit,sha={p.name:sha(p)for p in P().iterdir()if p.suffix in {'.npz','.py','.csv','.md'}}),indent=2))
