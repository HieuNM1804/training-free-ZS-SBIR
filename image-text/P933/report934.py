import numpy as np, csv,hashlib,json
from pathlib import Path as P
sha=lambda f:hashlib.sha256(P(f).read_bytes()).hexdigest()
rows=[['split','subset','contrast','pairs','mean','lo95','hi95','min_loo','max_loo']]
for k in (0,1):
 a=np.load(f'p933{k}.npz');o=np.load(f'../P302/{k}.npz');b=np.load(f'../P376/{k}.npz');z=np.load(f'../P865/p865b{k}.npz');ix=a['idx'];y=a['y'];w=a['words'].astype(int);c=b['w'][ix];n=len(y);C=len(set(y));sel=np.random.default_rng(42).integers(C,size=(10000,C));assert str(a['code'])==sha('p933.py') and all(np.array_equal(y,t['y'][ix])for t in (o,b,z)) and np.all(y[a['donor']]!=y) and np.isfinite(a['other']).all()
 ac=np.load(f'p934{k}.npz');assert sha('p934.py')==str(ac['code']) and str(ac['ref'])==sha(f'p933{k}.npz') and np.array_equal(ac['idx'],ix) and np.array_equal(ac['y'],y);print('same top32 dd',np.mean(np.load(f'../P301/{k}.npz')['h'][ix]==ac['tops'][:,0]));assert str(ac['cache'])==str(np.load(f'../P871/p871{k}.npz')['sha'])
 diff=lambda t:t[...,::2].astype(float)-t[...,1::2].astype(float)
 assert np.min(diff(a['self0']))>=0
 v=diff(o['ap'][:,w,y[:,None,None]].astype(float).mean(0));name=(w!=c[:,None,None]).reshape(n,2,16,2).all(-1);hard=z['ap'][ix].max(1)<.5
 for label,g in [('all',name),('hard',name&hard[:,None,None])]:
  den=np.bincount(y,(abs(v)*g).sum((1,2)),minlength=C);count=den[sel].sum(1)
  def win(t):return np.bincount(y,(50*g*(abs(v)+v*np.sign(diff(t)))).sum((1,2)),minlength=C)
  p,r,f=map(lambda h:win(a[h]),('other','self0','null'))
  dd=win(ac['full'][:,0]);nn=win(ac['full'][:,1]);q=np.bincount(y,(50*g*(abs(v)+v*ac['prior'])).sum((1,2)),minlength=C)
  for key,x in [('DD',dd),('N49',nn),('prior',q),('vs-DD',p-dd),('vs-N49',p-nn),('vs-prior',p-q)]:
   loo=(x.sum()-x)/(den.sum()-den);row=[k+1,label,key,g.sum(),x.sum()/den.sum(),*np.nanpercentile(x[sel].sum(1)/count,[2.5,97.5]),loo.min(),loo.max()];rows.append(row);print(*row[:4],np.round(row[4:7],3))
 for ix1,cc in enumerate([w,ac['tops'].astype(int)]):
  for t1 in range(2):
   h=cc[:,t1];val=o['ap'][:,h,y[:,None]];u=np.where(h==c[:,None],-1,val);U=np.mean([val[1-l,np.arange(n),u[l].argmax(1)] for l in [0,1]],axis=0)*100
   for label,g in [('all',np.ones(n,bool)),('hard',hard)]:
    x=np.bincount(y,U*g,minlength=C);den=np.bincount(y,g,minlength=C);row=[k+1,label,'oracle-'+['part0','part1','DD','N49'][ix1*2+t1],g.sum(),U[g].mean(),*np.percentile(x[sel].sum(1)/den[sel].sum(1),[2.5,97.5]),'',''];rows.append(row);print(row[2],label,round(row[4],3))
with open('effects934.csv','w',newline='')as f:csv.writer(f).writerows(rows)
