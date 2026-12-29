from pathlib import Path as P
import numpy as np,hashlib,csv,json
sha=lambda f:hashlib.sha256(P(f).read_bytes()).hexdigest()
audit={};rows=[['ext','pair','map','margin','vs','delta','lo','hi','positive','classes']]
for k in range(2):
 a=np.load(f'p875{k}.npz');b=np.load(f'../P873/p873{k}.npz');c=np.load(f'../P871/p871{k}.npz');assert all(np.array_equal(a[z],b[z]) and np.array_equal(a[z],c[z]) for z in ('idx','y')) and sha('p875.py')==str(a['code']) and str(a['cache'])==str(c['sha']);y=a['y'];w=np.bincount(y);assert (w==40).all() and len(y)==[1000,840][k];i=np.random.default_rng(42).integers(len(w),size=(10000,len(w)));x=a['scores'][:,0].astype(float)*100;err=x[:,:2]-b['scores'][:,0,:2].astype(float)*100
 audit[k]=[float(abs(err.mean(0)).max()),float(abs(err).max()),float(a['checks'].max()),float(a['audit'].max())];assert audit[k][0]<.01 and audit[k][2]<2e-5 and audit[k][3]<1e-4
 names=['DD','P376','AA','AB','BA','BB','-AA','-AB','-BA','-BB']
 for j,n in enumerate(names):
  for ref in ([j-4,1] if j>=6 else [1]):
   d=x[:,j]-x[:,ref];z=np.bincount(y,weights=d);ci=np.percentile(z[i].sum(1)/w[i].sum(1),[2.5,97.5]);r=[k+1,n,x[:,j].mean(),a['margins'][:,j].mean(),names[ref],d.mean(),*ci,(z>0).sum(),len(w)];rows.append(r)
   if ref!=1 or j<6:print(k+1,n,round(r[2],3),round(r[3],5),names[ref],np.round(r[5:8],2))
with open('effects.csv','w',newline='')as f:csv.writer(f).writerows(rows)
print(audit);P('manifest.json').write_text(json.dumps(dict(audit=audit,sha={p.name:sha(p)for p in P().iterdir()if p.suffix in {'.npz','.py','.csv','.md'}}),indent=2))
