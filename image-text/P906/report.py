from pathlib import Path
import numpy as np,csv,hashlib
sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
rows=[['ext','measure','quantity','mean','lo','hi','n_positive']]
for k,n in enumerate((25,21)):
 a=np.load(f'p906{k}.npz');b=np.load(f'p907{k}.npz');base=np.load(f'../P902/p903{k}.npz');z=np.load(f'../P902/p905{k}.npz')['D']
 assert str(a['code'])==sha('p906.py') and str(b['code'])==sha('p907.py') and str(a['src'])==sha(f'../P902/p903{k}.npz') and str(b['src'])==sha(f'p906{k}.npz')
 y=base['y'];D=b['D'];print('checks',k,a['drift'],max(b['err']),b['drift']);assert a['drift']==0 and max(b['err'])<2e-5 and np.max(abs(D[:,:,[0,3]]-z[:,:,[2,3]]))<2e-5
 idx=np.random.default_rng(42).integers(n,size=(10000,n));assert (np.bincount(y)==40).all()
 for m,v in zip(['all','200','head','tail','hits'],[100*D[:,0,:,0],100*D[:,1,:,0],100*D[:,0,:,1],100*D[:,0,:,2],D[:,1,:,4]]):
  F,H,G,P=v.T;prof=(H-F+P-G)/2;order=P-F-prof;assert np.max(abs(prof-order-H+G))<1e-8
  for l,x in zip(['F','profile_alone','order_alone','P902','profile','order','gap','interaction'],[F,H,G,P,prof,order,H-G,P-H-G+F]):
   u=np.bincount(y,weights=x)/40;row=[k+1,m,l,x.mean(),*np.percentile(u[idx].mean(1),[2.5,97.5]),int((u>0).sum())];rows.append(row)
   if l in ['profile','order','gap','interaction']:print(*row[:3],*np.round(row[3:6],4),row[6])
with open('effects.csv','w',newline='')as f:csv.writer(f).writerows(rows)
