from pathlib import Path
import numpy as np, csv,hashlib
f,g=[np.load('p762%d.npz'%k)for k in range(2)];assert all(z['code']==hashlib.sha256(Path('p762.py').read_bytes()).hexdigest()for z in [f,g]);assert (f['hashes'][:2]==g['hashes'][:2]).all();print('checks',f['err'],g['err'],max(f['checks']),max(g['checks']));idx=np.random.default_rng(42).integers(0,83,(10000,83));rows=[['where','mode','quantity','mean','lo','hi']]
a,b=[np.load('p761%d.npz'%k) for k in range(2)];id=np.r_[f['ids'],g['ids']];assert np.array_equal(np.sort(id),np.arange(83));v=np.vstack([f['v'],g['v']])[id.argsort()];print('count',f['counts'].sum()+g['counts'].sum());print('replay',abs(v[:,:2,0,:13].transpose(1,0,2)-a['v']).max());assert abs(v[:,:2,0,:13].transpose(1,0,2)-a['v']).max()<1e-6
names='AP tie source strict draw other positive negative persistent draw_vs_gallery other_after_draw draw_alone gallery_vs_Q pos_alone neg_alone photos_alone draw_vs_photos_alone'.split()
for m,r in enumerate(['original','common']):
 A=v[:,:,m,:]*100
 assert (abs(A[:,:,4:9].sum(-1)-A[:,:,3])<1e-7).all()
 if m:assert np.ptp(A[:,:,3],axis=1).max()<1e-9
 for i,z in enumerate(['DD','P376','cos_DD','cos_P376','diff_DD','diff_P376']):
  V=A[:,i] if i<4 else A[:,i-4]-A[:,i-2]
  for n,x in zip(names,V.T):
   row=[r,z,n,x.mean(),*np.quantile(x[idx].mean(1),[.025,.975])];rows.append(row)
   if n in ('strict','draw_vs_gallery','draw_vs_photos_alone','draw_alone','persistent') and (m or i in (2,3)):print(r,z,n,np.round(row[3:],3))
with open('results762.csv','w',newline='')as o:csv.writer(o).writerows(rows)
