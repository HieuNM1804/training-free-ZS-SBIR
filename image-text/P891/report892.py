from pathlib import Path
import numpy as np,csv,hashlib
sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
out=[['fold','query','group','metric','value','lo','hi','n','weight']]
for k in range(2):
 a=np.load(f'p892{k}.npz');q=np.load(f'p891b{k}.npz');assert np.array_equal(a['ids'],q['ids']) and str(a['parent'])==str(q['source']) and str(a['code'])==sha('p892.py');y=a['ids']//32;n=42-k;idx=np.random.default_rng(42).integers(n,size=(10000,n));z=a['parts'];assert np.max(abs(z[:,:,:,0].mean((0,1))))<1e-8 and np.max(abs(z[:,:,:,1]))<1e-8
 for j,query in enumerate(['N50','N49','F49']):
  for b,group in enumerate(['all','loss','tie']):
   v=z[:,:,j,2*b:2*b+2];ok=np.isfinite(v).all(2);valid=ok.any(1);v=(np.nan_to_num(v).sum(1)/ok.sum(1).clip(1)[:,None]);weight=a['weights'][:,:,j].mean(1) if b==1 else valid;w=np.bincount(y,weights=weight,minlength=n);den=w[idx].sum(1);x,y0=v.T
   for m,u in zip(['pos','neg','margin','pos+neg'],[x,y0,x-y0,x+y0]):
    t=np.bincount(y,weights=u,minlength=n);bounds=np.percentile(t[idx].sum(1)/den,[2.5,97.5]);out.append([k,query,group,m,t.sum()/w.sum(),*bounds,valid.sum(),weight.mean()]);
    if b and j:print(k,query,group,m,*np.round(out[-1][4:7],4),round(weight.mean(),4))
with open('parts892.csv','w',newline='') as f:csv.writer(f).writerows(out)
