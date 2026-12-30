from pathlib import Path as P
import numpy as np, hashlib, csv
sha=lambda f:hashlib.sha256(P(f).read_bytes()).hexdigest()
rows=[['ext','base','layer','n','effect','mean','lo','hi','wins','classes']]
for k in [0,1]:
 a=np.load(f'p943{k}.npz');b=np.load(f'p944{k}.npz');c=np.load(f'../P930/p931b{k}.npz');assert str(a['code'])==sha('p943.py') and str(b['code'])==sha('p944.py') and str(b['ref'])==sha(f'p943{k}.npz') and float(b['err'])<2e-5
 for t in ['idx','y']:assert np.array_equal(a[t],b[t]) and np.array_equal(a[t],c[t])
 assert np.array_equal(a['R'],c['R']);y=a['y'];C=len(set(y));idx=np.random.default_rng(42).integers(C,size=(10000,C))
 for j,base in enumerate(['P376','DD']):
  ok=a['R'][:,j,0]>=0;Y=y[ok];n=np.bincount(Y,minlength=C);x,h,l=a['R'][ok,j,3:].T;assert np.all((h>x)&(x>l));t=(x-l)/(h-l)
  for layer,name in enumerate(['early','middle']):
   z=a['O'][ok,j,:,layer].astype(float);s=z[...,0];q=a['choices'][ok,j,0,layer];assert (q>=0).all()
   def emit(key,v):
    w=np.bincount(Y,weights=v,minlength=C);a1=[k+1,base,name,len(v),key,v.mean(),*np.percentile(w[idx].sum(1)/n[idx].sum(1),[2.5,97.5]),(w>0).sum(),C];rows.append(a1)
    if name=='early':print(*a1[:5],np.round(a1[5:8],5))
   emit('percent_fixed',100*(q==0));emit('absolute',s[:,0]);
   for key,u in [('identity',z[...,1]),('shuffle',z[...,3]),('donor',b['donor'][ok,j,:,layer])]:
    g=s-u;emit('true-'+key,g[:,0]);emit('contrast-'+key,g[:,0]-t*g[:,1]-(1-t)*g[:,2])
with open('effects944.csv','w',newline='')as f:csv.writer(f).writerows(rows)
