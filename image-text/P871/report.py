from pathlib import Path as P
import numpy as np,hashlib,csv,json
sha=lambda f:hashlib.sha256(P(f).read_bytes()).hexdigest()
audit={};rows=[['ext','bank','effect','delta','lo','hi','wins','classes']];cells=[['ext','bank','photo','sketch','map']]
for k in (0,1):
 a=np.load(f'p872{k}.npz');b=np.load(f'../P867/p867{k}.npz');q=np.load(f'p871{k}.npz');assert all(np.array_equal(a[t],b[t]) and np.array_equal(a[t],q[t])for t in ['y','idx']) and sha('p872.py')==str(a['code']) and sha('p871.py')==str(q['code']) and str(a['cache'])==str(q['sha']);y=a['y'];w=np.bincount(y);assert (w==40).all();i=np.random.default_rng(42).integers(len(w),size=(10000,len(w)))
 v=a['scores'][:,:,0].astype(float).reshape(len(y),2,6,6)*100;ref=b['scores'][:,:,0].astype(float).reshape(len(y),2,3,3)*100;err=v[:,:,[0,3,5]][:,:,:,[0,3,5]]-ref;audit[k]=[float(abs(err.mean(0)).max()),float(abs(err).max()),float(max(a['checks']))];assert audit[k][0]<.01 and audit[k][2]<.00002
 def emit(name,d):
  z=np.bincount(y,weights=d);ci=np.percentile(z[i].sum(1)/w[i].sum(1),[2.5,97.5]);rows.append([k+1,n,name,d.mean(),*ci,int((z>0).sum()),len(w)])
  if n=='I':print(k+1,name,np.round([d.mean(),*ci],3))
 names='N50 cut add N49 F50 F49'.split()
 for n,x in zip(['601','32875','I'],[v[:,0],v[:,1],v[:,1]-v[:,0]]):
  if n!='I':cells.extend([[k+1,n,names[p],names[s],x[:,p,s].mean()]for p in range(6)for s in range(6)])
  u,h,d,b,f,z=[x[:,j,j]for j in range(6)];emit('joint',b-u);emit('drop',(h-u+b-d)/2);emit('redistribute',(d-u+b-h)/2);emit('drop_minus_redist',h-d);emit('query_first',f-u);emit('delete_after',z-f);emit('delete_average',(b-u+z-f)/2);emit('query_average',(f-u+z-b)/2);emit('delete_minus_query',b-f)
for file,r in [('effects',rows),('cells',cells)]:
 with open(file+'.csv','w',newline='')as f:csv.writer(f).writerows(r)
print(audit);P('manifest.json').write_text(json.dumps(dict(audit=audit,sha={f.name:sha(f)for f in P().iterdir()if f.suffix in {'.npz','.py','.csv','.md'}}),indent=2))
