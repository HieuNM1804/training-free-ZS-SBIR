import numpy as np, csv,hashlib,json
from pathlib import Path as P
sha=lambda f:hashlib.sha256(P(f).read_bytes()).hexdigest()
rows=[['split','subset','contrast','pairs','mean','lo95','hi95','min_loo','max_loo']]
for k in (0,1):
 a=np.load(f'p933{k}.npz');o=np.load(f'../P302/{k}.npz');b=np.load(f'../P376/{k}.npz');z=np.load(f'../P865/p865b{k}.npz');ix=a['idx'];y=a['y'];w=a['words'].astype(int);c=b['w'][ix];n=len(y);C=len(set(y));sel=np.random.default_rng(42).integers(C,size=(10000,C));assert str(a['code'])==sha('p933.py') and all(np.array_equal(y,t['y'][ix])for t in (o,b,z)) and np.all(y[a['donor']]!=y) and np.isfinite(a['other']).all()
 ac=np.load(f'p935{k}.npz');assert sha('p935.py')==str(ac['code']) and str(ac['ref'])==sha(f'p934{k}.npz') and np.array_equal(ac['idx'],ix) and np.array_equal(ac['y'],y) and ac['err']<1e-5;print('err',ac['err']);assert np.max(abs(ac['scores'][0]-np.load(f'p934{k}.npz')['full'][:,0]))<1e-5
 diff=lambda t:t[...,::2].astype(float)-t[...,1::2].astype(float)
 assert np.min(diff(a['self0']))>=0
 v=diff(o['ap'][:,w,y[:,None,None]].astype(float).mean(0));name=(w!=c[:,None,None]).reshape(n,2,16,2).all(-1);hard=z['ap'][ix].max(1)<.5
 for label,g in [('all',name),('hard',name&hard[:,None,None])]:
  den=np.bincount(y,(abs(v)*g).sum((1,2)),minlength=C);count=den[sel].sum(1)
  def win(t):return np.bincount(y,(50*g*(abs(v)+v*np.sign(diff(t)))).sum((1,2)),minlength=C)
  dd,par,rnd=map(win,ac['scores'])
  for key,x in [('DD',dd),('parity',par),('random',rnd),('DD-parity',dd-par),('random-parity',rnd-par),('DD-random',dd-rnd)]:
   loo=(x.sum()-x)/(den.sum()-den);row=[k+1,label,key,g.sum(),x.sum()/den.sum(),*np.nanpercentile(x[sel].sum(1)/count,[2.5,97.5]),loo.min(),loo.max()];rows.append(row);print(*row[:4],np.round(row[4:7],3))
with open('effects935.csv','w',newline='')as f:csv.writer(f).writerows(rows)
