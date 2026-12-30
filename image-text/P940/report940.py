from pathlib import Path as P
import numpy as np,csv,hashlib
sha=lambda p:hashlib.sha256(P(p).read_bytes()).hexdigest()
rows=[['ext','subset','metric','n','mean','lo','hi','wins','classes']]
for k in (0,1):
 a=np.load(f'p940b{k}.npz');b=np.load(f'../P933/p934{k}.npz');z=np.load(f'../P865/p865b{k}.npz');u=np.load(f'../P302/{k}.npz');r=np.load(f'../P376/{k}.npz');idx=a['idx'];y=a['y'];C=len(set(y));sel=np.random.default_rng(42).integers(C,size=(10000,C));assert sha('p940b.py')==str(a['code']) and sha(f'../P933/p935{k}.npz')==str(a['ref']) and np.array_equal(idx,b['idx']) and all(np.array_equal(p['y'][idx],y)for p in [z,u,r]);hard=z['ap'][idx].max(1)<.5
 diff=lambda v:v[...,::2]-v[...,1::2]
 w=b['tops'][:,0].astype(int);good=(w!=r['w'][idx,None]).reshape(len(y),16,2).all(-1);v=diff(u['ap'][:,w,y[:,None]].astype(float).mean(0));gaps=diff(a['own'].astype(float));near=(abs(gaps[:,0])*90<=.1);D=gaps[:,:1]-gaps[:,1:];p,q,s,t=np.sign(D).transpose(1,0,2);m=a['null'][:,0];old=np.sign(gaps[:,0]);print('check',k,np.mean(old<0),np.min(gaps[:,0]),a['own'].shape)
 for name,g in [('all',good&near),('hard',good&near&hard[:,None]),('far',good&~near)]:
  def emit(key,x,d=abs(v)):
   B=lambda x:np.bincount(y,(x*g).sum(1),minlength=C)
   l,j=B(x),B(d);row=[k+1,name,key,g.sum(),l.sum()/j.sum(),*np.nanpercentile(l[sel].sum(1)/j[sel].sum(1),[2.5,97.5]),int((l>0).sum()),C];rows.append(row)
   if name!='far':print(key,np.round(row[4:7],2))
  print(k+1,name,g.sum(),round((g*abs(v)).sum()/(good*abs(v)).sum()*100,2))
  for key,x in [('full',p),('rank',old),('other',m),('rand',q),('small',s)]:emit(key,50*(abs(v)+v*x))
  for key,x in [('vs-rank',old),('vs-other',m),('vs-rand',q),('vs-small',s)]:emit(key,50*v*(p-x))
  emit('small-rand',50*v*(s-t))
with open('effects940.csv','w',newline='') as f:csv.writer(f).writerows(rows)
