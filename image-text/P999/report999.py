from pathlib import Path as P
import numpy as np,hashlib,csv,json
rows=[['ext','sample','route','metric','n','mean','lo','hi','classes_up']]
for k in range(2):
 def load(folder,name):
  p=P('../P'+str(folder));f=p/f'{name}{k}.npz';assert hashlib.sha256(f.read_bytes()).hexdigest()==json.loads((p/'sha256.json').read_text())[f.name];return np.load(f)
 a=load(998,'p998');r=load(945,'p946');z=load(998,'audit998');assert all(np.array_equal(a[i],t[i])for i in ('idx','y')for t in (r,z))
 y=a['y'];n=a['n'];ids=np.repeat(np.arange(len(y)),n);v=(1+a['votes'].astype(float))/2;C=len(set(y));sel=np.random.default_rng(42).integers(C,size=(10000,C));other=a['pairs'][:,0]!=r['sources'][ids];out={}
 assert ((~other).sum()==a['stats'][:,1].sum())
 for label,m in [('all',np.ones(len(v),bool)),('other',other)]:
  num=np.bincount(ids[m],minlength=len(y));q=num>0;den=np.bincount(y[q],minlength=C);b=den[sel].sum(1)
  def avg(t):return np.bincount(ids[m],t[m],minlength=len(y))/num.clip(min=1)
  def emit(route,key,t):
   x=np.bincount(y[q],t[q],minlength=C)*100;w=x[sel].sum(1);row=[k+1,label,route,key,q.sum(),x.sum()/q.sum(),*np.percentile(w[b>0]/b[b>0],[2.5,97.5]),sum(x>0)];rows.append(row)
   if route=='photo' or (key=='both' and label=='all'):print(*row[:5],np.round(row[5:],4))
  joint={}
  for j,name in [(2,'native'),(3,'both_orig'),(4,'sketch'),(5,'photo')]:
   l,h=v[:,j].T;win=avg(l*h);lose=avg((1-l)*(1-h));perm=avg(l)*avg(h);joint[name]=win;out[label+name]=np.stack([win,lose,perm]);assert np.allclose((win-lose)[q],(avg(l)+avg(h)-1)[q]);
   if label=='all':assert np.allclose(z['accuracy'][j],[avg(l),avg(h)])
   for key,t in [('both',win),('neither',lose),('delta_perm',win-perm)]:emit(name,key,t)
  for name in ('both_orig','sketch'):emit('photo','vs_'+name,joint['photo']-joint[name])
 np.savez_compressed(f'p999{k}.npz',idx=a['idx'],y=y,n=n,**out)
with open('effects999.csv','w',newline='')as f:csv.writer(f).writerows(rows)
