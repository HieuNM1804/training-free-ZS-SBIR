from pathlib import Path
import numpy as np,csv
out=[['split','set','weight','rule','n','mean','lo','hi','positive']]
for k in (0,1):
 f=np.load(f'p846{k}.npz');a=np.load(f'../P302/{k}.npz');r=np.load(f'../P376/{k}.npz');ix=f['ids'].ravel();y=r['y'][ix];w=f['words'][:,32:].astype(int);s=f['stats'][:,:,32:].astype(float);n=len(w);assert (r['y'][ix]==f['y'].repeat(2)).all();ap=a['ap'][:,w,y[:,None]].astype(float);pairs=lambda u:u[...,::2]-u[...,1::2];d=pairs(ap);mask=(w!=r['w'][ix,None]).reshape(n,-1,2).all(-1);miss=r['ranks'][ix,2]>32
 for setname,valid in [('all',np.ones(n,bool)),('miss',miss)]:
  u=mask*valid[:,None];b=np.random.default_rng(42).integers(max(y)+1,size=(10000,max(y)+1))
  for weight,l,v in [('mean',abs(d.mean(0)),d.mean(0)),('cross',abs(d[::-1]),d)]:
   def total(z):return (z*u).reshape(-1,n,112).sum((0,2))
   den=np.bincount(y,weights=total(l));db=den[b].sum(1)
   def win(z):return total(l*(1+np.sign(v)*np.sign(z))*.5)*100
   base=win(1);p=win(pairs(s[:,4]));c=win(pairs(s[:,2]));m=win(pairs(s[:,1]))
   for name,val in [('rank',base),('signed',p),('shift',c),('aligned',m),('vs_rank',p-base),('vs_shift',p-c)]:
    num=np.bincount(y,weights=val);ci=np.percentile(num[b].sum(1)[db>0]/db[db>0],[2.5,97.5]);row=[k+1,setname,weight,name,valid.sum(),num.sum()/den.sum(),*ci,(num>0).sum()];out.append(row)
    if name in ('signed','vs_rank','vs_shift'):print(*row[:4],np.round(row[4:],3))
with Path('test847.csv').open('w',newline='') as g:csv.writer(g).writerows(out)
