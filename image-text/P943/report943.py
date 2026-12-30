from pathlib import Path as P
import hashlib,csv,numpy as np
sha=lambda f:hashlib.sha256(P(f).read_bytes()).hexdigest()
rows=[['ext','base','layer','n','type','mean','lo','hi']]
for k in (0,1):
 a=np.load(f'p943{k}.npz');b=np.load(f'../P930/p930{k}.npz');c=np.load(f'../P896/p897{k}.npz');assert sha(f'../P930/p931b{k}.npz')==str(a['src']) and sha('p943.py')==str(a['code']) and sha(f'../P930/p930{k}.npz')==str(a['ref']) and str(b['code'])==sha('../P930/p930.py') and str(b['ref'])==str(c['cache']) and np.array_equal(a['idx'],c['idx']) and np.array_equal(a['ap'],c['ap'][8]);y=a['y'];C=len(set(y));assert np.array_equal(y,c['y']);idx=np.random.default_rng(42).integers(C,size=(10000,C))
 for h,base in enumerate(['P376','DD']):
  r=a['R'][:,h];ok=r[:,0]>=0;w,u,v=r[ok,3:].T;assert np.all((u>w)&(w>v)&(u-w<=.05)&(w-v<=.05));p=(w-v)/(u-v);z=a['O'][ok,h].astype('f8');d=z[:,0]-p[:,None,None]*z[:,1]-(1-p[:,None,None])*z[:,2];n=np.bincount(y[ok],minlength=C);print(k,base,ok.sum(),len(y));win=lambda t:50+50*np.sign(t)
  for lay,name in enumerate(['conv','block6']):
   x,g,m,j=d[:,lay].T
   for key,t in [('geometry',win(x)),('aligned_grid',win(g)),('context',win(m)),('shuffle',win(j)),('vs-shuffle',win(x)-win(j)),('vs-identity',win(x)-win(g)),('margin',x),('unmatched',win(z[:,0,lay,0]-z[:,1,lay,0]))]:
    v1=np.bincount(y[ok],weights=t,minlength=C);r1=[k+1,base,name,ok.sum(),key,t.mean(),*np.percentile(v1[idx].sum(1)/n[idx].sum(1),[2.5,97.5])];rows.append(r1)
    if key in ['geometry','vs-identity','vs-shuffle']:print(name,key,np.round(r1[-3:],3))
with open('effects943.csv','w',newline='')as f:csv.writer(f).writerows(rows)
