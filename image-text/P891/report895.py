import numpy as np,csv,hashlib
from pathlib import Path
out=[['fold','anchor','start','donor','metric','pct','lo','hi']]
for k in (0,1):
 a=np.load(f'p895{k}.npz');b=np.load(f'p892{k}.npz');assert np.array_equal(a['ids'],b['ids']) and str(a['parent'])==str(b['parent']) and str(a['code'])==hashlib.sha256(Path('p895.py').read_bytes()).hexdigest() and np.allclose(a['weights'],b['weights']); y=a['ids']//32;n=42-k;idx=np.random.default_rng(42).integers(n,size=(10000,n));z=a['parts'];assert np.allclose(z.sum((-1,-2)),a['weights'].mean(1)[:,:,None,None]);
 for j,label in enumerate(['N50','N49','F49']):
  w=np.bincount(y,weights=a['weights'][:,:,j].mean(1));den=w[idx].sum(1)
  for h,old in enumerate(['N50','F49']):
   same,swap=z[:,j,h].transpose(1,0,2,3)
   for tag,d in zip(['same','swap','diff'],[same,swap,same-swap]):
    yes=d[:,0,1];no=d[:,1,0]
    for m,u in zip(['fix','break','net'],[yes,no,yes-no]):
     t=np.bincount(y,weights=100*u);lo,hi=np.percentile(t[idx].sum(1)/den,[2.5,97.5]);out.append([k,label,old,tag,m,t.sum()/w.sum(),lo,hi]);
     if m=='net' and j!=1 and tag=='diff':print(k,label,old,*np.round(out[-1][-3:],4))
with open('parts895.csv','w',newline='') as f:csv.writer(f).writerows(out)
