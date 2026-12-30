from pathlib import Path as P
import csv,numpy as np,hashlib,json
rows=[['split','baseline','subset','measure','n','mean','lo','hi']]
for k in range(2):
 def load(d,t):
  p=P('../P'+str(d));f=p/f'{t}{k}.npz';assert hashlib.sha256(f.read_bytes()).hexdigest()==json.loads((p/'sha256.json').read_text())[f.name];return np.load(f)
 a=load(977,'p977');b=load(980,'p980b');c=load(945,'p946');y=a['y'];C=len(set(y));sel=np.random.default_rng(42).integers(C,size=(10000,C));assert all(np.array_equal(t[i],a[i])for t in [b,c]for i in ['idx','y']);src=c['sources'];same=(y[:,None]==y)&(src[:,None]!=src);w=same/same.sum(1,keepdims=True);m=np.where(y[:,None]!=np.arange(C),a['mass'][:,:,1],-np.inf);p=m==m.max(2,keepdims=True);p=p/p.sum(2,keepdims=True);donor=w@p;data=[]
 def decomp(t,j):
  L=t['loss'][:,:,j];ap=t['ap'][:,:,j];bad=(L*p).sum(2);d=(L*donor).sum(2);z=np.stack([bad,L.sum(2)-bad,ap==0,bad-d,1-ap],-1);assert np.allclose(z[:,:,:3].sum(2),z[:,:,4]);return z
 T=decomp(a,1)
 for j,name in enumerate(['native','N49F49']):
  A=decomp(b,j);D=T-A;data.append(D)
  for group,q in [('all',np.ones_like(D[:,:,0],bool)),('both_hit',(A[:,:,2]+T[:,:,2])==0)]:
   B=lambda x:np.bincount(y,(x*q).sum(0),minlength=C);n=B(np.ones_like(q));den=n[sel].sum(1)
   for label,x in zip(['rival','others','empty','vs_donor','total','original_rival','p376_rival'],[*(D.transpose(2,0,1)),A[:,:,0],T[:,:,0]]):
    num=B(x)*100;row=[k+1,name,group,label,n.sum(),num.sum()/n.sum(),*np.percentile(num[sel].sum(1)/den,[2.5,97.5])];rows.append(row)
    if name=='N49F49' or group=='all' and label=='rival': print(k+1,name,group,label,np.round(row[5:],3))
 np.savez_compressed(f'p981{k}.npz',idx=a['idx'],y=y,difference=data)
with open('effects981.csv','w',newline='')as f:csv.writer(f).writerows(rows)
