from pathlib import Path as P
import numpy as np,hashlib,json,csv
sha=lambda f:hashlib.sha256(P(f).read_bytes()).hexdigest()
audit={};rows=[['ext','bank','effect','delta','lo','hi','wins','classes']]
for k in (0,1):
 a=np.load(f'p870{k}.npz');b=np.load(f'../P867/p867{k}.npz');assert all(np.array_equal(a[t],b[t])for t in ['y','idx']) and sha('p870.py')==str(a['code']);y=a['y'];w=np.bincount(y);assert (w==40).all();i=np.random.default_rng(42).integers(len(w),size=(10000,len(w)))
 v=a['scores'][:,:,0].astype(float).reshape(len(y),2,4,4)*100;ref=b['scores'][:,:,0].astype(float).reshape(len(y),2,3,3)*100;err=v[:,:,[0,3]][:,:,:,[0,3]]-ref[:,:,:2,:2];audit[k]=[float(abs(err.mean(0)).max()),float(abs(err).max()),float(max(a['checks']))];assert audit[k][0]<.01 and audit[k][2]<.00002
 def emit(name,d):
  z=np.bincount(y,weights=d);ci=np.percentile(z[i].sum(1)/w[i].sum(1),[2.5,97.5]);rows.append([k+1,n,name,d.mean(),*ci,int((z>0).sum()),len(w)])
  if n=='I':print(k+1,name,np.round([d.mean(),*ci],3))
 for n,x in zip(['601','32875','I'],[v[:,0],v[:,1],v[:,1]-v[:,0]]):
  u,h,d,b=[x[:,j,j]for j in range(4)];emit('joint',b-u);emit('order',(h-u+b-d)/2);emit('mass',(d-u+b-h)/2);emit('order_minus_mass',h-d)
  for t,j in [('order',1),('mass',2)]:
   emit(t+'_photo_only',x[:,j,0]-u);emit(t+'_sketch_only',x[:,0,j]-u)
with open('effects.csv','w',newline='')as f:csv.writer(f).writerows(rows)
print(audit);P('manifest.json').write_text(json.dumps(dict(audit=audit,sha={f.name:sha(f)for f in P().iterdir()if f.suffix in {'.npz','.py','.csv','.md'}}),indent=2))
