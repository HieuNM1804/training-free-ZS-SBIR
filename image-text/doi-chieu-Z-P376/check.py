from pathlib import Path
import csv,numpy as np
p=Path('..');rows=[['ext','metric','reference','candidate','base','score','delta','low','high','positive','classes']]
for k in range(2):
 a=np.load(p/f'P376/{k}.npz');y=a['y'];w=np.bincount(y);v=a['scores'][:,k].astype(float)*100;old=[r for r in csv.DictReader((p/'P238/classes.csv').open()) if int(r['split'])==k+1];names=np.load(p/f'P857/p857{k}.npz')['classes'].tolist();assert names==[r['class']for r in old] and np.array_equal(w,[int(r['n'])for r in old]);assert w.sum()==[14179,12694][k]
 boot=np.random.default_rng(42).integers(len(w),size=(10000,len(w)));den=w[boot].sum(1)
 def add(label,ref):
  tot=np.bincount(y,weights=v[:,2]);d=tot-ref;ci=np.percentile(d[boot].sum(1)/den,[2.5,97.5]);rows.append([k+1,['@all','@200'][k],label,'natural49',ref.sum()/len(y),v[:,2].mean(),d.sum()/len(y),*ci,int((d>0).sum()),len(w)])
 if k==0:
  archive=[np.load(p.resolve().parent/f'side-fp49-b1-z/{j}/paired.npz',allow_pickle=False) for j in (0,1)]
  assert all(d['classes'].tolist()==names and d['modes'][6:8].tolist()==['Z','Z_route'] for d in archive)
  ys=np.concatenate([d['class_ids'] for d in archive]);paths=np.concatenate([d['sketches'] for d in archive]);assert len(set(paths))==len(y) and np.array_equal(np.bincount(ys),w)
  for col,tag in [(6,'Z_original'),(7,'Z_route_archive')]:
   score=100*np.concatenate([d['AP'][:,col] for d in archive]).astype(float);add(tag,np.bincount(ys,weights=score))
 for key in ['D100_11','D90_11']:add('P238_'+key,w*np.array([float(r[key])for r in old]))
 for j,name in [(0,'DD'),(1,'native_sketch')]:add(name,np.bincount(y,weights=v[:,j]))
with open('paired.csv','w',newline='')as f:csv.writer(f).writerows(rows)
for r in rows[1:]:print(r[0],r[2],np.round(r[4:],4))
