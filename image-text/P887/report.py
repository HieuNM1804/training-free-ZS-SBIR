import numpy as np,csv,hashlib,json
from pathlib import Path as P
sha=lambda f:hashlib.sha256(P(f).read_bytes()).hexdigest()
rows=[['fold','grouping','outcome','effect','lo','hi','positive','classes']];audit={}
for k in range(2):
 z,a,b=[np.load(f'p{j}{k}.npz')for j in [887,888,889]];opp=np.load(f'p887{1-k}.npz');ref=np.load(f'../P885/p886{k}.npz');assert all(sha(f'p{j}.py')==str(x['code'])and np.array_equal(x['ids'],ref['ids'])for j,x in zip([887,888,889],[z,a,b]));assert all(x['src']==z['cache'] and x['ref']==opp['cache']for x in (a,b));assert z['source']==ref['source']
 w=np.bincount(a['ids']//32);i=np.random.default_rng(42).integers(len(w),size=(10000,len(w)));den=w[i].sum(1);t=a['terms'];u=t[:,0];d=100*(u[:,0]-u[:,1]);audit[k]=float(b['agree']);assert np.allclose(b['term'][:,:,:,0],t[:,:,:,1]);assert abs(np.average(d[:,0],weights=w)-100*np.diff(ref['ap'].mean((0,1),dtype=float))[0])<.0001
 def emit(label,y):
  ci=np.percentile((y*w)[i].sum(1)/den,[2.5,97.5]);rows.append([k,n,label,np.average(y,weights=w),*ci,int((y>0).sum()),len(w)]);print(k,n,label,np.round(rows[-1][3:6],3))
 for j,n in enumerate(['N50','N49','F49','mean','reverse']):
  q=b['term'][:,:,:,j];high=100*(q[:,0,0]-q[:,0,1]);emit('high-low',2*high-d[:,0]);emit('high',high);emit('correctHL',100*(2*b['good'][:,0,j]+u[:,0,0]-1));emit('repeatHL',100*(2*(q[:,1,0]-q[:,1,1])-(t[:,1,0,0]-t[:,1,1,0])))
print(audit)
with open('effects.csv','w',newline='')as f:csv.writer(f).writerows(rows)
P('manifest.json').write_text(json.dumps(dict(audit=audit,sha={f.name:sha(f)for f in P().iterdir()if f.suffix in {'.csv','.npz','.py','.md'}}),indent=2))
