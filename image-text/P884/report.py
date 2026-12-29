import numpy as np,hashlib,json,csv
from pathlib import Path as P
sha=lambda f:hashlib.sha256(P(f).read_bytes()).hexdigest()
rows=[['fold','metric','contrast','target','delta','lo','hi','positive_classes','classes']];audit={}
for k in (0,1):
 z=np.load(f'p884{k}.npz');b=np.load(f'../P879/p879{k}.npz');a=np.load(f'../P881/p881{k}.npz');ids=z['ids'];assert np.array_equal(ids,a['ids']) and str(z['code'])==sha('p884.py');c=ids//16;w=np.bincount(c//2);assert (w>=15).all() and len(w)==42-k and np.all(c%2==k);err=z['ap'][:,:2]-b['aps'].reshape(-1,2,3)[ids//32*16+ids%16];s=z['stats'].astype('d');assert np.isfinite(s).all()and abs(s).max()<=1.00001;ap=z['ap'].mean(1,dtype='d')*100
 audit[k]=[len(ids),float(abs(err).max()),float(abs(err.mean((0,1))).max()*100),float(max(z['checks'])),ap.mean(0).tolist()];print(k,audit[k]);assert audit[k][2]<.01 and audit[k][3]<2e-5
 idx=np.random.default_rng(42).integers(len(w),size=(10000,len(w)));den=w[idx].sum(1)
 def emit(mode,name,t,d):
  g=np.bincount(c//2,weights=d);ci=np.percentile(g[idx].sum(1)/den,[2.5,97.5]);rows.append([k,mode,name,t,d.mean(),*ci,int((g>0).sum()),len(w)]);print(mode,name,t,np.round(rows[-1][4:7],5))
 for l,r,n in [(0,1,'N49-N50'),(1,2,'F49-N49')]:
  emit('AP',n,'AP',ap[:,r]-ap[:,l]);
  for m,v in zip(['rank','top200'],s):
   u=(v[:,:,r]-v[:,:,l]).mean(-1);emit(m,n,'same',u[:,0]);emit(m,n,'other',u[:,1]);emit(m,n,'net',u[:,0]-u[:,1]);emit(m,n,'both',v[:,0,r,r]-v[:,0,l,l]);
with open('results.csv','w',newline='')as f:csv.writer(f).writerows(rows)
P('manifest.json').write_text(json.dumps(dict(audit=audit,sha={p.name:sha(p)for p in P().iterdir()if p.suffix in {'.npz','.py','.csv','.md'}}),indent=2))
