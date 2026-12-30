import csv,hashlib,numpy as np
from pathlib import Path as P
sha=lambda p:hashlib.sha256(P(p).read_bytes()).hexdigest()
rows=[['ext','test','arm','n','mean','lo','hi']];names='P376 CLIP N49_F49 AB BA Aperm permA randomAB randomBA A B'.split()
for k in (0,1):
 a=np.load(f'p961{k}.npz');r=np.load(f'../P930/p931b{k}.npz');y=a['y'];C=len(set(y));idx=np.random.default_rng(42).integers(C,size=(10000,C));v=a['mask'];h=a['groups'];nn=a['near'];assert np.array_equal(v,v[nn]) and np.array_equal(h,h[nn]) and np.array_equal(a['R'][:,0],r['R'][:,0]);assert str(a['code'])==sha('p961.py') and str(a['ref'])==sha(f'../P930/p931b{k}.npz') and np.array_equal(a['ap'][:,0],r['ap'][:,3]) and max(a['err'])<2e-5
 print('ext',k+1,len(np.unique(h)),np.bincount(v),'cost',a['elapsed'],a['built'],a['peak'],'err',max(a['err']))
 def emit(title,name,q,d):
  b=np.bincount(y[q],d,minlength=C);n=np.bincount(y[q],minlength=C);row=[k+1,title,name,len(d),d.mean(),*np.percentile(b[idx].sum(1)/n[idx].sum(1),[2.5,97.5])];rows.append(row)
  if title in ['AP','P376']or name in ['B','A','AB','BA']:print(title,name,len(d),np.round(row[4:],3))
 for name,d in zip(names,a['ap'].T):emit('AP',name,np.arange(len(y)),100*d.astype(float))
 for z,title in enumerate(['P376','A','B']):
  b=a['R'][:,z];q=b[:,0]>=0;w,u,l=b[q,3:].T;p=(w-l)/(u-l);s=a['O'][q,z].astype(float);D=50+50*np.sign(s[:,0]-p[:,None]*s[:,1]-(1-p[:,None])*s[:,2]);
  for name,d in zip(names,D.T):emit(title,name,q,d)
  for i in [3,4]:
   for j in [1,2,i+2]:emit(title,names[i]+'-'+names[j],q,D[:,i]-D[:,j])
with open('effects961.csv','w',newline='')as fp:csv.writer(fp).writerows(rows)
