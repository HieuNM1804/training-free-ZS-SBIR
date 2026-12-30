from pathlib import Path
import numpy as np,csv,hashlib
sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
out=[['fold','anchor','group','move','value','lo','hi','n','weight','positive_classes']]
for k in range(2):
 a=np.load(f'p893b{k}.npz');q=np.load(f'p892{k}.npz');assert np.array_equal(a['ids'],q['ids']) and str(a['parent'])==str(q['parent']) and str(a['code'])==sha('p893b.py') and np.allclose(a['weights'],q['weights']);y=a['ids']//32;n=42-k;idx=np.random.default_rng(42).integers(n,size=(10000,n));z=a['parts'];assert np.isfinite(z).all();names=['N50','N49','F49']
 for j,query in enumerate(names):
  assert np.max(abs(z[:,:,j,j,1]-(q['parts'][:,:,j,2]-q['parts'][:,:,j,3])))<1e-8
  weight=a['weights'][:,:,j].mean(1);w=np.bincount(y,weights=weight,minlength=n);den=w[idx].sum(1)
  for b,group in enumerate(['raw','specific','swapped']):
   v=z[:,:,j].mean(1);v=v[:,:,b] if b<2 else v[:,:,0]-v[:,:,1]
   for l in (0,2):
    u=v[:,1]-v[:,l];t=np.bincount(y,weights=u,minlength=n);bounds=np.percentile(t[idx].sum(1)/den,[2.5,97.5]);out.append([k,query,group,'N49-'+names[l],t.sum()/w.sum(),*bounds,len(y),weight.mean(),sum(t>0)])
    if b==1 or l==0:print(k,query,group,names[l],*np.round(out[-1][4:7],5))
with open('parts893.csv','w',newline='') as f:csv.writer(f).writerows(out)
