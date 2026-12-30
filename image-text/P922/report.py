from pathlib import Path
import hashlib,numpy as np,csv
sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
rows=[['split','depth','metric','mean','l95','h95','wins','classes']]
for i in [0,1]:
 a=np.load(f'p922{i}.npz');assert sha('p922.py')==str(a['code']) and sha(f'../P896/p897{i}.npz')==str(a['ref']);y=a['y'];C=len(set(y));sel=np.random.default_rng(42).integers(C,size=(10000,C));assert (np.bincount(y)==40).all()
 for n,d,R in zip(a['n'],a['D'],a['R']):
  avg=np.stack([d[y==c].mean(0)for c in range(C)]);ap=avg[:,0]*100;empty=avg[:,1]*100;H,L=R*100/40
  assert np.allclose(H+L+ap+empty,100)
  def emit(name,v):
   ci=np.percentile(v[sel].mean(1),[2.5,97.5]);rows.append([i+1,n,name,v.mean(),*ci,(v>0).sum(),C]);print(i+1,n,name,np.round([v.mean(),*ci],3))
  emit('N49-N50',ap[:,3]-ap[:,0]);emit('empty',empty[:,0]-empty[:,3]);emit('N49-DD',ap[:,3]-ap[:,4]);emit('high',H[:,0]-H[:,3]);emit('low',L[:,0]-L[:,3]);z=H-L;emit('high-low',z[:,0]-z[:,3]);emit('order-mass',z[:,2]-z[:,1]);emit('order',.5*(z[:,0]-z[:,3]+z[:,2]-z[:,1]));emit('mass',.5*(z[:,0]-z[:,3]-z[:,2]+z[:,1]));print('baseline',ap.mean(0).round(4),'check',max(a['err']))
with open('effects.csv','w',newline='')as f:csv.writer(f).writerows(rows)
