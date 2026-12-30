from pathlib import Path as P
import numpy as np,hashlib,csv,json
sha=lambda p:hashlib.sha256(P(p).read_bytes()).hexdigest()
rows=[['ext','bank','subset','metric','n','mean','lo','hi','minLOO','maxLOO']]
for k in (0,1):
 a=np.load(f'p939{k}.npz');b=np.load(f'../P933/p934{k}.npz');z=np.load(f'../P865/p865b{k}.npz');u=np.load(f'../P302/{k}.npz');r=np.load(f'../P376/{k}.npz');idx=a['idx'];y=a['y'];C=len(set(y));sel=np.random.default_rng(42).integers(C,size=(10000,C));assert sha('p939.py')==str(a['code']) and sha(f'../P933/p934{k}.npz')==str(a['ref']) and np.array_equal(idx,b['idx']) and all(np.array_equal(p['y'][idx],y)for p in [z,u,r]);hard=z['ap'][idx].max(1)<.5
 diff=lambda v:v[...,::2]-v[...,1::2]
 for i,bank in enumerate(['DD','N49']):
  w=b['tops'][:,i].astype(int);good=(w!=r['w'][idx,None]).reshape(len(y),16,2).all(-1);v=diff(u['ap'][:,w,y[:,None]].astype(float).mean(0));own=np.sign(diff(a['own'][:,:,i])).mean(1);null=a['null'][:,i];same=a['same'][:,i]
  for name,g in [('all',good),('hard',good&hard[:,None]),('easy',good&~hard[:,None])]:
   def emit(tag,x,d=abs(v)):
    B=lambda t:np.bincount(y,(t*g).sum(1),minlength=C)
    num,den=B(x),B(d);loo=(num.sum()-num)/(den.sum()-den);row=[k+1,bank,name,tag,g.sum(),num.sum()/den.sum(),*np.nanpercentile(num[sel].sum(1)/den[sel].sum(1),[2.5,97.5]),loo.min(),loo.max()];rows.append(row)
    if name!='easy':print(*row[:4],np.round(row[5:8],3))
   for key,p in [('own',own),('order',1),('other',null),('same',same)]:emit(key,50*(abs(v)+v*p))
   emit('vs-order',50*v*(own-1));emit('vs-other',50*v*(own-null));emit('coverage',100*abs(v)*(abs(own)==1));emit('conditional',50*(abs(v)+v*own)*(abs(own)==1),abs(v)*(abs(own)==1))
with open('effects939.csv','w',newline='') as f:csv.writer(f).writerows(rows)
