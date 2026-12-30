from pathlib import Path as P
import csv,numpy as np,hashlib
sha=lambda p:hashlib.sha256(P(p).read_bytes()).hexdigest()
rows=[['split','route','contrast','mean','low','high','classes_up']]
for k in range(2):
 a=np.load(f'p969{k}.npz');m=np.load(f'p968{k}.npz');r=np.load(f'p967{k}.npz');u=np.load(f'p966{k}.npz');y=a['y'];C=len(set(y));sel=np.random.default_rng(42).integers(C,size=(10000,C));assert all(np.array_equal(t[i],a[i]) for t in [m,r,u] for i in ['idx','y']);assert a['code']==sha('p969.py') and a['ref']==sha(f'p966{k}.npz') and a['b']==m['b'] and max(a['control'])<1e-5 and max(a['err'])<2e-5;print('costs',k,u['elapsed'],r['elapsed'],a['elapsed'],a['peak'],'err',max(a['control']),max(a['err']),abs(r['checks'][:,:,:4]).max())
 v=a['rows'][:,0].astype(float)*100;b=m['rows'][:,0].astype(float)*100;assert np.array_equal(v[:,:2],b[:,:2]);
 for j,route in enumerate(['P376','DD']):
  x=v[:,2+6*j:8+6*j].T;raw=b[:,5+4*j];base=v[:,j];n=np.bincount(y,minlength=C)
  def emit(label,d):
   L=np.bincount(y,weights=d,minlength=C);ci=np.percentile(L[sel].sum(1)/n[sel].sum(1),[2.5,97.5]);row=[k+1,route,label,d.mean(),*ci,(L>0).sum()];rows.append(row);print(route,label,np.round(row[3:6],4),row[6])
  for name,d in zip(['patch','reverse','positive','negative','null_small','null_original'],x):emit(name,d-base)
  emit('others-minus-negative',x[:3].mean(0)-x[3]);emit('null-minus-negative',x[4]-x[3]);emit('original_null-minus-negative',x[5]-raw)
with open('effects969.csv','w',newline='')as f:csv.writer(f).writerows(rows)
