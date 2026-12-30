import hashlib,numpy as np,csv
from pathlib import Path
sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
rows=[['ext','method','baseline','quantity','mean','lo','hi','n_positive']]
for k,n in enumerate([25,21]):
 b=np.load(f'p903{k}.npz');a=np.load(f'p905{k}.npz');assert str(a['src'])==sha(f'p903{k}.npz') and str(a['code'])==sha('p905.py');assert max(a['err'])<2e-5
 y=b['y'];assert (np.bincount(y)==40).all();D=a['D']*100;assert abs(D[:,k,:,0]-b['v'][:,0]*100).max()<.002;print(k,'checks',max(a['err']),D[:,:,:,0].mean(0))
 idx=np.random.default_rng(42).integers(n,size=(10000,n));print('tie',a['ties'].mean(0))
 for j,o in [(3,2),(4,2),(3,4),(3,1),(2,1)]:
  d=D[:,:,j]-D[:,:,o];full=d[:,0,0];tr=d[:,1,0];tail=d[:,0,2];scale=d[:,0,1]-d[:,0,3];tie=d[:,0,3]-tr
  assert abs(full-tr-tail-scale-tie).max()<.001
  for m,v in zip(['all','200','gap','tail','head','denom','tie'],[full,tr,full-tr,tail,d[:,0,1],scale,tie]):
   w=np.bincount(y,weights=v)/40;row=[k+1,j,o,m,v.mean(),*np.percentile(w[idx].mean(1),[2.5,97.5]),(w>0).sum()];rows.append(row)
   if (j,o)==(3,2) or m in ['gap','all','200'] and j==3:print(*row[:4],*np.round(row[4:7],4),row[-1])
with open('crossed.csv','w',newline='')as f:csv.writer(f).writerows(rows)
