from pathlib import Path as P
import numpy as np,hashlib,json,csv
sha=lambda p:hashlib.sha256(P(p).read_bytes()).hexdigest()
rows=[['ext','route','band','metric','n','mean','lo','hi']]
for k in range(2):
 a=np.load(f'p997b{k}.npz');b=np.load(f'../P996/p996{k}.npz');r=np.load(f'../P930/p931b{k}.npz');y=a['y'];C=len(set(y));sel=np.random.default_rng(42).integers(C,size=(10000,C));assert a['code']==sha('p997b.py') and a['ref']==sha(f'../P996/p996{k}.npz') and all(np.array_equal(a[i],v[i])for i in ('y','idx')for v in (b,r));print('cost',k,a['elapsed'],a['peak'],max(a['err']))
 for h,route in enumerate(['P376','DD']):
  z=a['ranks'][:,h];O=a['O'][:,h];old=r['R'][:,h,0]>=0;assert np.array_equal(old,(z>0)&(z<=(200 if k else 17100))) and np.array_equal(a['chosen'][old,h],r['R'][old,h,:3]) and np.array_equal(O[old],b['O'][old,h]);x,l,u=O.transpose(1,0,2);D=50+25*(np.sign(x-l)+np.sign(x-u));print(k+1,route,'missing',sum(z<0))
  for key,ok in [('all',z>0),('top200',(z>0)&(z<=200)),('later',z>200)]:
   if not ok.any():continue
   n=np.bincount(y[ok],minlength=C);den=n[sel].sum(1)
   for name,v in [('win',D[:,0]),('shuffle',D[:,1]),('vs_shuffle',D[:,0]-D[:,1]),('vs_text',D[:,0]-D[:,3]),('replay',D[:,5])]:
    g=np.bincount(y[ok],weights=v[ok],minlength=C);num=g[sel].sum(1);row=[k+1,route,key,name,sum(ok),v[ok].mean(),*np.percentile(num[den>0]/den[den>0],[2.5,97.5])];rows.append(row)
    if name=='win' or (h==0 and name=='vs_shuffle'):print(key,name,sum(ok),np.round(row[5:],3))
with open('effects997.csv','w',newline='')as f:csv.writer(f).writerows(rows)
