from pathlib import Path
import numpy as np,csv,json,hashlib
f,g=[np.load('p761%d.npz'%k) for k in range(2)];assert all(z['code']==hashlib.sha256(Path('p761.py').read_bytes()).hexdigest() for z in [f,g]);assert (f['hashes'][:2]==g['hashes'][:2]).all();print(f['err'],g['err'],f['checks'],g['checks']);idx=np.random.default_rng(42).integers(0,83,(10000,83));rows=[['mode','component','mean','lo','hi']]
names='AP tie source strict drawing other_source positive negative remaining draw_vs_gallery other_after_draw draw_alone gallery_vs_Q'.split();data=np.vstack([f['v'],g['v']]).transpose(0,2,1)*100
for v,m in zip(data,['DD','P376','CLS','FP_msg']):
 assert np.max(np.abs(v[:3].sum(0)+v[4:9].sum(0)-100))<1e-5
 for n,x in zip(names,v):
  row=[m,n,x.mean(),*np.quantile(x[idx].mean(1),[.025,.975])];rows.append(row);print(m,n,np.round(row[2:],3))
with open('results.csv','w',newline='')as o:csv.writer(o).writerows(rows)
