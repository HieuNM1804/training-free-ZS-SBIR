from pathlib import Path as P
import numpy as np,csv,hashlib,json,sys,time
sha=lambda f:hashlib.sha256(P(f).read_bytes()).hexdigest()
rows=[['split','base','n','support','metric','mean','l95','h95','positive_classes']]
for k in (0,1):
 p=P(f'p945b{k}.npz');assert p.exists();a=np.load(p);b=np.load(f'../P943/p943{k}.npz');assert str(a['ref'])==sha(f'../P943/p943{k}.npz') and str(a['code'])==sha('p945b.py') and max(a['err'])<2e-5 and all(np.array_equal(a[t],b[t]) for t in ['idx','y'])
 t0=a['audit'];print('mismatch',t0[t0[:,0]!=t0[:,1]][:8],len(t0),'replay',a['err'].max());assert t0[:,2].max()<2e-5
 assert np.array_equal(a['ids'],np.argwhere(b['R'][:,:,0]>=0));y=a['y'];C=len(set(y));ix=np.random.default_rng(42).integers(C,size=(10000,C))
 for j,base in enumerate(['P376','DD']):
  match=a['ids'][:,1]==j;ind=a['ids'][match,0];Y=y[ind];n=np.bincount(Y,minlength=C);r=b['R'][ind,j];x,u,v=r[:,3:].T;w=(x-v)/(u-v);assert np.all((w>0)&(w<1))
  for m,name in enumerate(['selected','equal','diagonal','axial']):
   pos=a['v'][match,:,m,0].astype(float);null=a['v'][match,:,m,1].astype(float)
   gap=lambda z:z[:,0]-w*z[:,1]-(1-w)*z[:,2]
   for key,t in [('true',pos[:,0]),('wrong',pos[:,0]-gap(pos)),('donor',null[:,0]),('specific',pos[:,0]-null[:,0]),('A',gap(pos)),('B',gap(pos-null))]:
    z=np.bincount(Y,t,minlength=C);v1=[k+1,base,len(Y),name,key,t.mean(),*np.percentile(z[ix].sum(1)/n[ix].sum(1),[2.5,97.5]),(z>0).sum()];rows.append(v1)
    if name in ['selected','equal'] and (j==0 or key in ['A','B']):print(*v1[:5],np.round(v1[5:8],5))
with open('effects945.csv','w',newline='')as f:csv.writer(f).writerows(rows)
