from pathlib import Path as P
import numpy as np, hashlib,csv
sha=lambda f:hashlib.sha256(P(f).read_bytes()).hexdigest()
rows=[['split','comparison','test','n','mean','low','high']]
for k in (0,1):
 z=np.load(f'p954{k}.npz');m=np.load(f'p952b{k}.npz');b=np.load(f'../P930/p931b{k}.npz');a=np.load(f'../P945/p946{k}.npz');assert str(m['code'])==sha('p952b.py') and str(z['code'])==sha('p954.py') and str(z['ref'])==sha(f'p952b{k}.npz') and str(z['source'])==sha(f'../P945/p946{k}.npz') and str(z['ref2'])==sha(f'../P930/p931b{k}.npz') and m['err'].max()<1e-5
 y=z['y'];C=len(set(y));sel=np.random.default_rng(42).integers(C,size=(10000,C));assert all(np.array_equal(z[i],v[i])for i in ('idx','y')for v in (m,b,a));print(k,'cost',m['elapsed'],m['err'].max(),z['elapsed'],z['built'],z['peak'])
 def table(title,q,R):
  n=np.bincount(y[q],minlength=C);X=R.T
  for name,t in zip(['map','shuffled','attn','photo','photo_minus_joint','raw','gain_shuffle','gain_attn','gain_photo'],[*X,X[0]-X[1],X[0]-X[2],X[0]-X[3]]):
   h=np.bincount(y[q],t,minlength=C);row=[k+1,title,name,len(t),t.mean(),*np.percentile(h[sel].sum(1)/n[sel].sum(1),[2.5,97.5])];rows.append(row);print(title,name,len(t),np.round(row[-3:],3)) if name in ('map','gain_photo')else None
 for j,title in enumerate(['source_same','source_other','class_other']):table(title,np.arange(len(y)),z['stats'][:,:,j]*100)
 for j,title in enumerate(['P376','DD']):
  r=b['R'][:,j];ok=r[:,0]>=0;w,u,v=r[ok,3:].T;assert np.all((u>w)&(w>v)&(u-w<=.05)&(w-v<=.05));p=(w-v)/(u-v);t=z['O'][ok,j].astype(float);d=t[:,0]-p[:,None]*t[:,1]-(1-p[:,None])*t[:,2];table(title,ok,50+50*np.sign(d))
with open('effects954.csv','w',newline='')as fp:csv.writer(fp).writerows(rows)
