from pathlib import Path
import csv,numpy as np,hashlib,json
sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
rows=[['split','bank','readout','effect','lo','hi','positive','classes']];audit={};cells=[['split','bank','photo','sketch','mAP']]
for k in range(2):
 a=np.load(f'p867{k}.npz');b=np.load(f'../P864/p864{k}.npz');y=a['y'];w=np.bincount(y);assert all(np.array_equal(a[t],b[t])for t in ['idx','y']);assert (w==40).all()and len(y)==[1000,840][k] and sha('p867.py')==str(a['code']);v=a['scores'][:,:,0].astype(float).reshape(len(y),2,3,3)*100
 err=v[:,1,2,[2,1]]-b['scores'][:,0,:2].astype(float)*100;audit[k]=dict(mean_diff=err.mean(0).tolist(),max_abs=float(abs(err).max()),max_kd=float(a['checks'].max()));assert np.max(abs(err.mean(0)))<.01 and max(a['checks'])<2e-5,audit
 i=np.random.default_rng(42).integers(len(w),size=(10000,len(w)));m=['N50','N49','F49']
 for g,n in enumerate(['601','32875']):
  for p in range(3):
   for s in range(3):cells.append([k+1,n,m[p],m[s],v[:,g,p,s].mean()])
 def emit(label,d):
  z=np.bincount(y,weights=d)/w;ci=np.percentile(z[i].mean(1),[2.5,97.5]);rows.append([k+1,n,label,d.mean(),*ci,(z>0).sum(),len(w)])
  if n=='I':print(k+1,label,np.round([d.mean(),*ci],3))
 for n,x in zip(['601','32875','I'],[v[:,0],v[:,1],v[:,1]-v[:,0]]):
  for label,l,r in [('remove',0,1),('query',1,2),('all',0,2)]:
   u,s,p,b=x[:,l,l],x[:,l,r],x[:,r,l],x[:,r,r];emit(label,b-u);emit(label+'_sketch',(s-u+b-p)/2);emit(label+'_photo',(p-u+b-s)/2)
  emit('query_minus_remove',x[:,2,2]+x[:,0,0]-2*x[:,1,1]);emit('query_photo_fixed',x[:,2,2]-x[:,2,1]);emit('remove_photo_fixed',x[:,2,1]-x[:,2,0])
for f,x in [('effects.csv',rows),('cells.csv',cells)]:
 with open(f,'w',newline='')as h:csv.writer(h).writerows(x)
print(audit);Path('manifest.json').write_text(json.dumps(dict(audit=audit,sha={f.name:sha(f)for f in Path().iterdir()if f.suffix in {'.py','.npz','.csv','.md'}}),indent=2))
