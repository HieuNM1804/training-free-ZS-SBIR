import numpy as np,csv,hashlib
from pathlib import Path as P
sha=lambda f:hashlib.sha256(P(f).read_bytes()).hexdigest()
rows=[['ext','anchor','group','prefix','score','q','n_classes','triples','mean','lo','hi','classes_above_half']]
for k,n in enumerate([25,21]):
 a=np.load(f'p916{k}.npz');b=np.load(f'p915{k}.npz');assert str(a['code'])==sha('p916.py') and str(a['src'])==sha(f'p914{k}.npz');i=b['idx'];y=b['y'];rank=np.load(f'../P376/{k}.npz')['ranks'][i].min(1);hard=np.load(f'../P865/p865b{k}.npz')['ap'][i].max(1)<.5;idx=np.random.default_rng(42).integers(n,size=(10000,n))
 print(k,sha(f'p916{k}.npz'))
 for j in range(4):
  for g,mask in [('all',y>=0),('below32',rank>32),('hard',hard),('in32',(rank>0)&(rank<=32)),('missing',rank==0)]:
   ok=mask&(a['n'][:,j]>0);w=np.bincount(y[ok],minlength=n);den=w[idx].sum(1);keep=den>0
   if not ok.any():continue
   v=a['W'][ok,j];assert np.isfinite(v).all() and np.all(v[:,[3,6][j//2]]==.5)
   for l,name in enumerate('visual logit postCos P376 softPhoto softSketch DD mismatch'.split()):
    z=v[:,l];u=np.bincount(y[ok],weights=z,minlength=n);row=[k+1,['P376','DD'][j//2],g,['all','200'][j%2],name,ok.sum(),sum(w>0),a['n'][ok,j].sum(),z.mean(),*np.percentile(u[idx].sum(1)[keep]/den[keep],[2.5,97.5]),sum(u>.5*w)];rows.append(row)
    if g in ('all','below32','hard') and l==0:print(*row[:8],*np.round(row[8:11],5))
with open('matches916.csv','w',newline='')as f:csv.writer(f).writerows(rows)
