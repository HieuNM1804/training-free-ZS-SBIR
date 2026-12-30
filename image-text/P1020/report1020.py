from pathlib import Path as P
import numpy as np,hashlib,csv
sha=lambda f:hashlib.sha256(P(f).read_bytes()).hexdigest()
rows=[]
for k,C in enumerate((25,21)):
 a=np.load(f'p1020{k}.npz');b=np.load(f'../P1018/p1018b{k}.npz');y=a['y'];X=a['records'];E=a['evidence'];assert (np.bincount(y)==40).all() and len(y)==40*C and a['code']==sha('p1020.py') and a['ref']==sha(f'../P930/p931b{k}.npz') and all(np.array_equal(a[t],b[t]) for t in ['idx','y','out']) and np.allclose(X[...,0],b['records'][...,0]);print('split',k+1,'time',float(a['elapsed']),'err',max(a['err']))
 sel=np.random.default_rng(42).integers(C,size=(10000,C))
 def est(num,den):
  d=np.bincount(y,den);u=np.bincount(y,num*100);return np.r_[u.sum()/d.sum(),u[sel].sum(1)/d[sel].sum(1)]
 def log(name,z):
  lo,hi=np.percentile(z[1:],[2.5,97.5]);rows.append([k+1,name,z[0],lo,hi]);print(name,*np.round(rows[-1][2:],4))
 Z={}
 for j in (0,1):
  L=X[...,1+2*j:3+2*j];tot=L.sum(-1);w=2*tot.prod(2)/tot.sum(2).clip(min=1e-20)
  for label,t in [('div',E[:,0,j]),('conf',E[:,1,j]),('more',np.broadcast_to([1.,0.],E[:,0,j].shape))]:
   choice=(t[:,0]<t[:,1]).astype(int);vote=L[np.arange(len(y)),:,:,choice];W=w*(t[:,0]!=t[:,1])[:,None];prob=vote/tot.clip(min=1e-20);val=(1+prob[:,:,1]-prob[:,:,0])/2;Z[j,label]=est((W*val).sum(1),W.sum(1));log(str(j)+label,Z[j,label]);
   if label=='div':log(f'covered{j}',est(vote[:,:,1].sum(1)*(t[:,0]!=t[:,1]),np.ones(len(y))))
 for label,j in [('more',0),('conf',0),('div',1)]:log('vs_'+label,Z[0,'div']-Z[j,label])
with P('effects1020.csv').open('w',newline='')as f:
 w=csv.writer(f);w.writerow(['split','signal','estimate','lo','hi']);w.writerows(rows)
