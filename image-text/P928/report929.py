from pathlib import Path as P
import numpy as np,hashlib,csv
sha=lambda f:hashlib.sha256(P(f).read_bytes()).hexdigest()
rows=[['split','baseline','mass','term','contrast','mean','lo','hi','loo_low','loo_high']]
for k in (0,1):
 a=np.load(f'p929{k}.npz');b=np.load(f'../P896/p897{k}.npz');assert str(a['code'])==sha('p929.py') and str(a['cache'])==str(b['cache']) and np.array_equal(a['ap'],b['ap'][8]) and np.array_equal(a['y'],b['y']) and np.array_equal(a['idx'],b['idx']);y=a['y'];C=len(set(y));idx=np.random.default_rng(42).integers(C,size=(10000,C));assert (np.bincount(y)==40).all()
 for i,tag in enumerate(('uniform','DD200','visual200')):
  w=a['mass'][:,i];assert np.isfinite(w).all() and (w>=0).all() and (w<=1.00001).all();print(k+1,tag,'w',w.mean())
  if i==0:assert np.allclose(w,1)
  z,l=a['v'][:,:,:,i];assert np.isfinite(z).all()
  for term,v in [('all',z),('linear',l),('remainder',z-l)]:
   o,s,r=v
   for cname,g in [('same-other',s-r),('own-same',o-s),('own',o),('same',s),('other',r)]:
    x=np.bincount(y,weights=g)/40
    if i==0 and cname=='own-same':assert np.max(abs(x))<1.e-10
    loo=(x.sum()-x)/(C-1);out=[k+1,tag,w.mean(),term,cname,x.mean(),*np.percentile(x[idx].mean(1),[2.5,97.5]),loo.min(),loo.max()];rows.append(out)
    if cname in ('same-other','own-same','own'):print(term,cname,np.round(out[5:8],5))
with open('effects929.csv','w',newline='')as f:csv.writer(f).writerows(rows)
